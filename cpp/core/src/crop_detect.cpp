#include "vml/crop_detect.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "crop_detect_parts.h"
#include "vml/app_log.h"
#include "vml/black_bars_rule.h"
#include "vml/decoding_trust.h"
#include "vml/joining_thread.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/stored_file.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"

namespace vml {

using namespace crop_parts;

namespace {

// Max mean luma for a dark line (mirrors black_bars_rule.cpp's dark_mean), stored in cache keys.
constexpr double dark_limit = 32.0 / 255.0;

// Max cached file crop answers (LRU cap).
constexpr std::size_t remembered_answers = 512;
// Cache schema version; bumped whenever detection rules change so stale entries
// are ignored (v2: Intel lossless H.264 fix; v3: pre-RTX-50 NVIDIA lossless fix;
// v4: HandBrake rule; v5: even-sized odd frames; v6: odd bars rounded up & per-edge thin bars).
constexpr int store_version = 6;
// Max cached pair placement decisions and schema version (bumped when place_by_content changes).
constexpr std::size_t remembered_placements = 512;
constexpr int placement_version = 1;

// Serializes AnswerKey as [path, size, modified_ns, sampled_duration, dark_limit].
nlohmann::ordered_json key_json(const AnswerKey& key) {
    return nlohmann::ordered_json::array({key.path, key.size, key.modified_ns, key.sampled_duration, key.limit});
}

AnswerKey key_from(const nlohmann::json& text) {
    return {text.at(0).get<std::string>(), text.at(1).get<long long>(), text.at(2).get<long long>(),
            text.at(3).get<double>(), text.at(4).get<double>()};
}

// Serializes BarEdges as [top, bottom, left, right].
nlohmann::ordered_json edges_json(const BarEdges& edges) {
    return nlohmann::ordered_json::array({edges.top, edges.bottom, edges.left, edges.right});
}

BarEdges edges_from(const nlohmann::json& text) {
    return {text.at(0).get<int>(), text.at(1).get<int>(), text.at(2).get<int>(), text.at(3).get<int>()};
}

// Serializes detection findings stored alongside a cached crop box.
nlohmann::ordered_json findings_json(const CropAnswer& answer) {
    const BarFindings& found = *answer.findings;
    nlohmann::ordered_json text{{"decoded", found.decoded},       {"judged", found.judged},
                                {"median", edges_json(found.median)}, {"taken", edges_json(found.taken)},
                                {"shape_changes", found.shape_changes}, {"too_few", found.too_few},
                                {"found_utc", answer.found_utc}, {"seconds", answer.seconds}};
    if (found.passed_over) {
        text["passed_over"] = edges_json(*found.passed_over);
    }
    return text;
}

// Parses optional findings alongside a cached box, ignoring malformed entries.
void read_findings(const nlohmann::json& text, CropAnswer& answer) {
    try {
        BarFindings found;
        found.decoded = text.at("decoded").get<std::size_t>();
        found.judged = text.at("judged").get<std::size_t>();
        found.median = edges_from(text.at("median"));
        found.taken = edges_from(text.at("taken"));
        found.shape_changes = text.at("shape_changes").get<bool>();
        found.too_few = text.at("too_few").get<bool>();
        if (text.contains("passed_over")) {  // absent in older cache entries
            found.passed_over = edges_from(text.at("passed_over"));
        }
        answer.found_utc = text.at("found_utc").get<std::string>();
        answer.seconds = text.at("seconds").get<double>();
        answer.findings = found;
    } catch (const nlohmann::json::exception&) {
        answer.found_utc.clear();
    }
}

// Thread-safe LRU cache and in-flight deduplicator for black-bar detection
// answers and pair placement decisions, backed by a JSON file.
class Answers {
public:
    void set_store(std::function<std::filesystem::path()> store, bool writes) {
        const std::lock_guard lock(mutex_);
        store_ = std::move(store);
        writes_ = writes;
        store_read_.reset();
    }

    // Clears in-memory cached answers (not in-flight markers) and forces a store reload.
    void forget() {
        const std::lock_guard lock(mutex_);
        boxes_.clear();
        placements_.clear();
        store_read_.reset();
    }

    // Removes one file's cached box and any pair placements referencing it,
    // persisting the update to disk if anything was removed.
    void drop(const AnswerKey& key) {
        const std::lock_guard lock(mutex_);
        read_store();
        bool dropped = false;
        if (const auto found = find(key); found != boxes_.end()) {
            boxes_.erase(found);
            dropped = true;
        }
        for (auto at = placements_.begin(); at != placements_.end();) {
            if (at->first.source == key || at->first.test == key) {
                at = placements_.erase(at);
                dropped = true;
            } else {
                ++at;
            }
        }
        if (dropped) {
            write_store();
        }
    }

    std::optional<CropAnswer> lookup(const VideoInfo& info, bool reload_on_miss) {
        if (info.scaled_to) return std::nullopt;  // The key doesn't identify a mid-stream size change.
        const auto key = answer_key(info, info.duration);
        if (!key) return std::nullopt;
        const std::lock_guard lock(mutex_);
        if (!reload_on_miss) read_store();
        auto found = find_valid(*key, info);
        if (reload_on_miss && found == boxes_.end()) {
            store_read_.reset();  // Another process may have written a new answer.
            read_store();
            found = find_valid(*key, info);
        }
        return found == boxes_.end() ? std::nullopt : std::optional(found->second);
    }

    // Returns the cached placement for `key`, or claims responsibility for
    // computing it (returning nullopt; caller must call settle_placement).
    // Waits if another thread is already computing it.
    std::optional<Placement> claim_placement(const PlacementKey& key, const CancelToken& cancel) {
        std::unique_lock lock(mutex_);
        while (true) {
            read_store();
            if (const auto found = find_placement(key); found != placements_.end()) {
                placements_.splice(placements_.end(), placements_, found);
                return found->second.chosen;
            }
            if (!placing_.contains(key)) {
                placing_.insert(key);
                return std::nullopt;
            }
            // Another caller is decoding this pair; wait for it to settle.
            settled_.wait_for(lock, 100ms);
            if (cancel.cancelled()) {
                throw Cancelled();
            }
        }
    }

    // Stores a pair's placement decision (persisting if `lasting`), clears its
    // in-flight marker, and wakes waiting callers.
    void settle_placement(const PlacementKey& key, const std::optional<Placement>& decided, bool lasting) {
        {
            const std::lock_guard lock(mutex_);
            read_store();
            if (decided) {
                if (const auto found = find_placement(key); found != placements_.end()) {
                    placements_.erase(found);
                }
                placements_.emplace_back(key, KeptPlacement{*decided, lasting});
                while (placements_.size() > remembered_placements) {
                    placements_.pop_front();
                }
                if (lasting) {
                    write_store();
                }
            }
            placing_.erase(key);
        }
        settled_.notify_all();
    }

    // Returns the cached crop box for `key`, or claims responsibility for
    // detecting it (returning nullopt; caller must call settle).
    // Waits if another thread is already detecting it.
    std::optional<CropBox> claim(const AnswerKey& key, const VideoInfo& info, const CancelToken& cancel) {
        std::unique_lock lock(mutex_);
        while (true) {
            read_store();
            if (const auto found = find_valid(key, info); found != boxes_.end()) {
                boxes_.splice(boxes_.end(), boxes_, found);
                return found->second.box;
            }
            if (!in_flight_.contains(key)) {
                in_flight_.insert(key);
                return std::nullopt;
            }
            // Another caller is detecting this file; wait for it to finish.
            settled_.wait_for(lock, 100ms);
            if (cancel.cancelled()) {
                throw Cancelled();
            }
        }
    }

    // Stores a detected answer (if present), clears its in-flight marker, and
    // wakes waiting callers.
    void settle(const AnswerKey& key, const std::optional<CropAnswer>& answer) {
        {
            const std::lock_guard lock(mutex_);
            read_store();
            if (answer) {
                if (const auto found = find(key); found != boxes_.end()) {
                    boxes_.erase(found);
                }
                boxes_.emplace_back(key, *answer);
                while (boxes_.size() > remembered_answers) {
                    boxes_.pop_front();
                }
                write_store();
            }
            in_flight_.erase(key);
        }
        settled_.notify_all();
    }

private:
    // Cached placement decision; `lasting` is false for undecoded/spoiled results
    // that should not be persisted across sessions.
    struct KeptPlacement {
        Placement chosen;
        bool lasting = true;
    };

    using Boxes = std::list<std::pair<AnswerKey, CropAnswer>>;

    Boxes::iterator find(const AnswerKey& key) {
        return std::find_if(boxes_.begin(), boxes_.end(), [&key](const auto& item) { return item.first == key; });
    }

    Boxes::iterator find_valid(const AnswerKey& key, const VideoInfo& info) {
        const auto found = find(key);
        if (found == boxes_.end() || found->second.box.fits(info.width, info.height)) return found;
        // Stored keys for compressed video have no dimensions. Discard only the bad answer
        // so it cannot mask a corrected entry when the store is reloaded.
        boxes_.erase(found);
        return boxes_.end();
    }

    std::list<std::pair<PlacementKey, KeptPlacement>>::iterator find_placement(const PlacementKey& key) {
        return std::find_if(placements_.begin(), placements_.end(),
                            [&key](const auto& item) { return item.first == key; });
    }

    // Loads cached placement decisions from the store JSON, as older than those in memory.
    void read_placements(const nlohmann::json& data) {
        if (data.value("placements_version", 0) != placement_version || !data.contains("placements") ||
            !data["placements"].is_array()) {
            return;
        }
        const auto newer = placements_.begin();
        for (const nlohmann::json& item : data["placements"]) {
            try {
                const PlacementKey key{key_from(item.at(0)), key_from(item.at(1)), item.at(2).get<std::string>()};
                const nlohmann::json& chosen = item.at(3);
                if (find_placement(key) == placements_.end()) {
                    const Placement place = chosen.is_null() ? Placement() : Placement(chosen.get<std::size_t>());
                    placements_.emplace(newer, key, KeptPlacement{place, true});
                }
            } catch (const nlohmann::json::exception&) {
                continue;
            }
        }
        while (placements_.size() > remembered_placements) {
            placements_.pop_front();
        }
    }

    std::optional<std::filesystem::path> store_path() const {
        if (!store_) {
            return std::nullopt;
        }
        try {
            return store_();
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }

    // Loads the store JSON once per configured store path, its answers as older than those in memory. One that cannot
    // be read now is tried again at the next call, and not written until then (write_store): the answers found
    // meanwhile stay in memory. An answer dropped meanwhile comes back with it.
    void read_store() {
        const std::optional<std::filesystem::path> path = store_path();
        if (!path || path == store_read_) {
            return;
        }
        const auto [state, data] = read_stored_json(*path);
        if (state == StoredState::unreadable) {
            if (writes_ && path != told_unreadable_) {
                logger.warning(platform::path_text(*path) + " could not be read: black-bar answers are not kept in it "
                                                            "until it can be, so as not to write over it");
                told_unreadable_ = path;
            }
            return;
        }
        store_read_ = path;
        if (!data.is_object() || data.value("version", 0) != store_version || !data.contains("boxes") ||
            !data["boxes"].is_array()) {
            return;
        }
        read_placements(data);
        const auto newer = boxes_.begin();
        for (const nlohmann::json& item : data["boxes"]) {
            try {
                const AnswerKey answer = key_from(item.at(0));
                const nlohmann::json& box = item.at(1);
                // Reject invalid coordinates before converting JSON numbers to native ints.
                if (!box.is_array() || box.size() != 4 ||
                    !std::all_of(box.begin(), box.end(), [](const nlohmann::json& part) {
                        return part.is_number_unsigned() && part.get<std::uint64_t>() <= std::numeric_limits<int>::max();
                    })) {
                    continue;
                }
                if (find(answer) == boxes_.end()) {
                    CropAnswer kept;
                    kept.box = CropBox{box.at(0).get<int>(), box.at(1).get<int>(), box.at(2).get<int>(),
                                       box.at(3).get<int>()};
                    if (item.size() > 2) {  // findings omitted in older cache entries
                        read_findings(item.at(2), kept);
                    }
                    boxes_.emplace(newer, answer, std::move(kept));
                }
            } catch (const nlohmann::json::exception&) {
                continue;
            }
        }
        while (boxes_.size() > remembered_answers) {
            boxes_.pop_front();
        }
    }

    // Persists all cached answers and lasting placements atomically. Concurrent
    // writers may overwrite each other's newest entry, which will just be re-detected. Not where the store at this
    // path has not been read: everything it holds would go.
    void write_store() {
        const std::optional<std::filesystem::path> path = writes_ ? store_path() : std::nullopt;
        if (!path || path != store_read_) {
            return;
        }
        nlohmann::ordered_json boxes = nlohmann::ordered_json::array();
        for (const auto& [key, answer] : boxes_) {
            const CropBox& box = answer.box;
            nlohmann::ordered_json item{key_json(key), {box.w, box.h, box.x, box.y}};
            if (answer.findings) {
                item.push_back(findings_json(answer));
            }
            boxes.push_back(std::move(item));
        }
        nlohmann::ordered_json placements = nlohmann::ordered_json::array();
        for (const auto& [key, kept] : placements_) {
            if (kept.lasting) {
                placements.push_back(nlohmann::ordered_json::array(
                    {key_json(key.source), key_json(key.test), key.places,
                     kept.chosen ? nlohmann::ordered_json(*kept.chosen) : nlohmann::ordered_json()}));
            }
        }
        const nlohmann::ordered_json data{{"version", store_version},
                                          {"boxes", boxes},
                                          {"placements_version", placement_version},
                                          {"placements", placements}};
        try {
            // Use `replace` error handler because Linux file paths need not be valid UTF-8.
            write_file_whole(*path, data.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace));
        } catch (const std::runtime_error& error) {
            logger.warning("Could not keep black-bar answers in " + platform::path_text(*path) + ": " + error.what());
        }
    }

    std::mutex mutex_;
    std::condition_variable settled_;
    Boxes boxes_;
    std::set<AnswerKey> in_flight_;
    std::list<std::pair<PlacementKey, KeptPlacement>> placements_;  // LRU order, newest last
    std::set<PlacementKey> placing_;  // pairs currently being decoded
    std::function<std::filesystem::path()> store_;
    bool writes_ = true;  // false = read-only store
    std::optional<std::filesystem::path> store_read_;
    std::optional<std::filesystem::path> told_unreadable_;  // logged once
};

Answers& answers() {
    static Answers kept;
    return kept;
}

}  // namespace

namespace crop_parts {

// Formats a box for logs: "3840x1608 at 0,276".
std::string box_text(const CropBox& box) {
    return std::to_string(box.w) + "x" + std::to_string(box.h) + " at " + std::to_string(box.x) + "," +
           std::to_string(box.y);
}

// Builds a cache key for `info`, or nullopt if the file cannot be stat'd.
std::optional<AnswerKey> answer_key(const VideoInfo& info, double sampled_duration) {
    const std::filesystem::path& path = info.path;
    std::error_code error;
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(std::filesystem::absolute(path, error), error);
    if (error) {
        return std::nullopt;
    }
    const std::optional<platform::FileStamp> stamp = platform::file_stamp(resolved);
    if (!stamp) {
        return std::nullopt;
    }
    std::string name = platform::path_text(resolved);
    if (info.format_name == "rawvideo") {  // include dimensions since raw YUV has no header
        name += "|" + std::to_string(info.width) + "x" + std::to_string(info.height);
    }
    return AnswerKey{std::move(name), static_cast<long long>(stamp->size), stamp->modified_ns,
                     python_round(sampled_duration, 3), python_round(dark_limit, 6)};
}

std::optional<CropAnswer> held_crop_answer(const VideoInfo& info) {
    return answers().lookup(info, /*reload_on_miss=*/false);
}

std::optional<Placement> claim_placement(const PlacementKey& key, const CancelToken& cancel) {
    return answers().claim_placement(key, cancel);
}

void settle_placement(const PlacementKey& key, const std::optional<Placement>& decided, bool lasting) {
    answers().settle_placement(key, decided, lasting);
}

}  // namespace crop_parts

void set_crop_store(std::function<std::filesystem::path()> store, bool writes) {
    answers().set_store(std::move(store), writes);
}

void forget_crop_answers() { answers().forget(); }

std::optional<CropAnswer> kept_crop_answer(const VideoInfo& info) {
    return answers().lookup(info, /*reload_on_miss=*/true);
}

void forget_crop_answer(const VideoInfo& info) {
    // Drop any box cached before a mid-stream size change was discovered.
    if (const std::optional<AnswerKey> key = answer_key(info, info.duration)) {
        answers().drop(*key);
    }
}

CropBox detect_crop(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel,
                    const std::optional<std::string>& hwaccel, const std::string& scale_algorithm) {
    const double sampled_duration = info.duration;  // sample across the full video
    // Skip caching when scaled_to is set (cache key identifies only the file, not scaling).
    const std::optional<AnswerKey> key =
        info.scaled_to ? std::nullopt : answer_key(info, sampled_duration);
    if (key) {
        if (const std::optional<CropBox> kept = answers().claim(*key, info, cancel)) {
            return *kept;
        }
    }
    std::optional<CropBox> box;
    BarFindings findings;
    bool gpu_pictures = false;
    const auto began = std::chrono::steady_clock::now();
    try {
        box = detect_uncached(findings, gpu_pictures, ffmpeg, info, sampled_duration, cancel, hwaccel,
                              scale_algorithm);
        logger.info("Black bars in " + platform::path_text(info.path.filename()) + ": picture " + box_text(*box) +
                    " of " + std::to_string(info.frame_size().first) + "x" + std::to_string(info.frame_size().second));
    } catch (const CropDetectError& error) {
        logger.warning("Black-bar detection failed for " + platform::path_text(info.path.filename()) + ": " +
                       error.what());
        if (key) {
            answers().settle(*key, std::nullopt);
        }
        throw;
    } catch (...) {
        if (key) {
            answers().settle(*key, std::nullopt);
        }
        throw;
    }
    if (key) {
        // Discard results decoded on a GPU that was distrusted during detection;
        // the run will retry on CPU.
        const bool spoiled = gpu_pictures && gpu_decoding_distrusted().has_value();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        const CropAnswer answer{*box, findings, utc_text(std::chrono::system_clock::now()), seconds};
        answers().settle(*key, spoiled ? std::nullopt : std::optional(answer));
    }
    return *box;
}

std::pair<CropBox, CropBox> detect_pair(const std::string& ffmpeg, const VideoInfo& source,
                                        const VideoInfo& distorted, const CancelToken& cancel,
                                        const std::optional<std::string>& source_hwaccel,
                                        const std::optional<std::string>& distorted_hwaccel,
                                        const std::string& scale_algorithm) {
    // Detect both videos in parallel (~2x faster). Wait for both threads before
    // rethrowing, prioritizing Cancelled over other errors.
    std::optional<CropBox> boxes[2];
    std::exception_ptr errors[2];
    const auto detect = [&](int index, const VideoInfo& info, const std::optional<std::string>& hwaccel) {
        try {
            boxes[index] = detect_crop(ffmpeg, info, cancel, hwaccel, scale_algorithm);
        } catch (...) {
            errors[index] = std::current_exception();
        }
    };
    {
        JoiningThread reference([&] {
            app_log::set_thread_name("crop-reference");
            detect(0, source, source_hwaccel);
        });
        detect(1, distorted, distorted_hwaccel);
    }
    for (const std::exception_ptr& error : errors) {
        if (error) {
            try {
                std::rethrow_exception(error);
            } catch (const Cancelled&) {
                throw;
            } catch (...) {
            }
        }
    }
    for (const std::exception_ptr& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    return {*boxes[0], *boxes[1]};
}

}  // namespace vml
