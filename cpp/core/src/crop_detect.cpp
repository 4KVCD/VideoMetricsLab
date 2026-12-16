#include "vml/crop_detect.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <list>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "crop_detect_parts.h"
#include "vml/app_log.h"
#include "vml/black_bars_rule.h"
#include "vml/decoding_trust.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"

namespace vml {

using namespace crop_parts;

namespace {

// How bright a dark line's mean may be (black_bars_rule.cpp's dark_mean),
// for the answers' key.
constexpr double dark_limit = 32.0 / 255.0;

// How many files' answers to remember (a bound against an extreme session).
constexpr std::size_t remembered_answers = 512;
// Raised when the detection itself changes what it finds, so that older
// answers in the store are ignored. 2: Intel's GPU decoded lossless H.264
// to other pixels before (pick_decode); 3: so did NVIDIA's before the RTX 50
// series; 4: HandBrake's rule in place of FFmpeg's cropdetect; 5: an odd-sized
// video's picture is even-sized; 6: odd bars rounded up to even and the
// thinner bars counted edge by edge, as HandBrake does.
constexpr int store_version = 6;
// How many pairs' placements to remember, and the version of the decisions the store keeps: raised when
// place_by_content's choice changes, so that older decisions are ignored.
constexpr std::size_t remembered_placements = 512;
constexpr int placement_version = 1;

// A file's key as the store writes it: [path, size, modified, sampled duration, dark limit].
nlohmann::ordered_json key_json(const AnswerKey& key) {
    return nlohmann::ordered_json::array({key.path, key.size, key.modified_ns, key.sampled_duration, key.limit});
}

AnswerKey key_from(const nlohmann::json& text) {
    return {text.at(0).get<std::string>(), text.at(1).get<long long>(), text.at(2).get<long long>(),
            text.at(3).get<double>(), text.at(4).get<double>()};
}

// Bars as the store writes them: [top, bottom, left, right].
nlohmann::ordered_json edges_json(const BarEdges& edges) {
    return nlohmann::ordered_json::array({edges.top, edges.bottom, edges.left, edges.right});
}

BarEdges edges_from(const nlohmann::json& text) {
    return {text.at(0).get<int>(), text.at(1).get<int>(), text.at(2).get<int>(), text.at(3).get<int>()};
}

// What an answer was decided from, as the store keeps it beside the box.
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

// The findings beside a stored box; left out where they are of another shape.
void read_findings(const nlohmann::json& text, CropAnswer& answer) {
    try {
        BarFindings found;
        found.decoded = text.at("decoded").get<std::size_t>();
        found.judged = text.at("judged").get<std::size_t>();
        found.median = edges_from(text.at("median"));
        found.taken = edges_from(text.at("taken"));
        found.shape_changes = text.at("shape_changes").get<bool>();
        found.too_few = text.at("too_few").get<bool>();
        if (text.contains("passed_over")) {  // not kept by builds before it
            found.passed_over = edges_from(text.at("passed_over"));
        }
        answer.found_utc = text.at("found_utc").get<std::string>();
        answer.seconds = text.at("seconds").get<double>();
        answer.findings = found;
    } catch (const nlohmann::json::exception&) {
        answer.found_utc.clear();
    }
}

// The answers, newest last, and the files being detected now (a second
// caller for the same file waits for that answer instead of decoding it
// again).
class Answers {
public:
    void set_store(std::function<std::filesystem::path()> store, bool writes) {
        const std::lock_guard lock(mutex_);
        store_ = std::move(store);
        writes_ = writes;
        store_read_.reset();
    }

    // Forgets every answer kept (not those being detected now), and reads
    // the store again when next asked.
    void forget() {
        const std::lock_guard lock(mutex_);
        boxes_.clear();
        placements_.clear();
        store_read_.reset();
    }

    // Forgets one answer, and the placements of the pairs the file is in, in
    // the store too (read first, so that its other answers stay); nothing is
    // written when it had none.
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

    // The answer this process holds for `key`, the store read once (as
    // claim reads it), not again.
    std::optional<CropAnswer> held(const AnswerKey& key) {
        const std::lock_guard lock(mutex_);
        read_store();
        const auto found = find(key);
        return found != boxes_.end() ? std::optional(found->second) : std::nullopt;
    }

    // The kept decision of a pair, or nothing once this caller has been
    // given the job of deciding it (then it must call settle_placement).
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
            // Another caller is decoding its pictures: wait for its decision
            settled_.wait_for(lock, 100ms);
            if (cancel.cancelled()) {
                throw Cancelled();
            }
        }
    }

    // Keeps a pair's decision (if any), in the store where `lasting`, and
    // wakes the callers waiting for it.
    void settle_placement(const PlacementKey& key, const std::optional<Placement>& decided, bool lasting) {
        {
            const std::lock_guard lock(mutex_);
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

    // The kept box, or nothing once this caller has been given the job of
    // detecting it (then it must call settle).
    std::optional<CropBox> claim(const AnswerKey& key, const CancelToken& cancel) {
        std::unique_lock lock(mutex_);
        while (true) {
            read_store();
            if (const auto found = find(key); found != boxes_.end()) {
                boxes_.splice(boxes_.end(), boxes_, found);
                return found->second.box;
            }
            if (!in_flight_.contains(key)) {
                in_flight_.insert(key);
                return std::nullopt;
            }
            // Another caller is on it: wait for it to finish, either way.
            settled_.wait_for(lock, 100ms);
            if (cancel.cancelled()) {
                throw Cancelled();
            }
        }
    }

    // The answer this process holds for `key`, else the store's: read again,
    // for answers a process of its own wrote since.
    std::optional<CropAnswer> kept(const AnswerKey& key) {
        const std::lock_guard lock(mutex_);
        auto found = find(key);
        if (found == boxes_.end()) {
            store_read_.reset();
            read_store();
            found = find(key);
        }
        return found != boxes_.end() ? std::optional(found->second) : std::nullopt;
    }

    // Keeps a detected answer (if any), and wakes the callers waiting for it.
    void settle(const AnswerKey& key, const std::optional<CropAnswer>& answer) {
        {
            const std::lock_guard lock(mutex_);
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
    // A pair's decision, and whether the store keeps it (not where its
    // pictures could not be decoded, or came from a GPU found wrong).
    struct KeptPlacement {
        Placement chosen;
        bool lasting = true;
    };

    std::list<std::pair<AnswerKey, CropAnswer>>::iterator find(const AnswerKey& key) {
        return std::find_if(boxes_.begin(), boxes_.end(), [&key](const auto& item) { return item.first == key; });
    }

    std::list<std::pair<PlacementKey, KeptPlacement>>::iterator find_placement(const PlacementKey& key) {
        return std::find_if(placements_.begin(), placements_.end(),
                            [&key](const auto& item) { return item.first == key; });
    }

    // The placements the store keeps (beside the boxes, of their version).
    void read_placements(const nlohmann::json& data) {
        if (data.value("placements_version", 0) != placement_version || !data.contains("placements") ||
            !data["placements"].is_array()) {
            return;
        }
        for (const nlohmann::json& item : data["placements"]) {
            try {
                const PlacementKey key{key_from(item.at(0)), key_from(item.at(1)), item.at(2).get<std::string>()};
                const nlohmann::json& chosen = item.at(3);
                if (find_placement(key) == placements_.end()) {
                    placements_.emplace_back(
                        key, KeptPlacement{chosen.is_null() ? Placement() : Placement(chosen.get<std::size_t>()),
                                           true});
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

    // Reads the store's answers, once per store file.
    void read_store() {
        const std::optional<std::filesystem::path> path = store_path();
        if (!path || path == store_read_) {
            return;
        }
        store_read_ = path;
        std::ifstream file(*path, std::ios::binary);
        if (!file) {
            return;
        }
        std::stringstream text;
        text << file.rdbuf();
        nlohmann::json data;
        try {
            data = nlohmann::json::parse(python_json_readable(text.str()));
        } catch (const nlohmann::json::exception&) {
            return;
        }
        if (!data.is_object() || data.value("version", 0) != store_version || !data.contains("boxes") ||
            !data["boxes"].is_array()) {
            return;
        }
        read_placements(data);
        for (const nlohmann::json& item : data["boxes"]) {
            try {
                const AnswerKey answer = key_from(item.at(0));
                const nlohmann::json& box = item.at(1);
                if (find(answer) == boxes_.end()) {
                    CropAnswer kept;
                    kept.box = CropBox{box.at(0).get<int>(), box.at(1).get<int>(), box.at(2).get<int>(),
                                       box.at(3).get<int>()};
                    if (item.size() > 2) {  // what it was decided from: not kept by builds before these records
                        read_findings(item.at(2), kept);
                    }
                    boxes_.emplace_back(answer, std::move(kept));
                }
            } catch (const nlohmann::json::exception&) {
                continue;
            }
        }
        while (boxes_.size() > remembered_answers) {
            boxes_.pop_front();
        }
    }

    // Writes every answer to the store, replacing it whole. At worst, two
    // processes writing at once lose one's newest answer, detected again.
    void write_store() {
        const std::optional<std::filesystem::path> path = writes_ ? store_path() : std::nullopt;
        if (!path) {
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
            // replace: Linux's file names need not be UTF-8.
            write_file_whole(*path, data.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace));
        } catch (const std::runtime_error& error) {
            logger.warning("Could not keep black-bar answers in " + platform::path_text(*path) + ": " + error.what());
        }
    }

    std::mutex mutex_;
    std::condition_variable settled_;
    std::list<std::pair<AnswerKey, CropAnswer>> boxes_;
    std::set<AnswerKey> in_flight_;
    std::list<std::pair<PlacementKey, KeptPlacement>> placements_;  // newest last
    std::set<PlacementKey> placing_;  // the pairs whose pictures are being decoded now
    std::function<std::filesystem::path()> store_;
    bool writes_ = true;  // false: the store is read, never written
    std::optional<std::filesystem::path> store_read_;
};

Answers& answers() {
    static Answers kept;
    return kept;
}

}  // namespace

namespace crop_parts {

// A box for the log: "3840x1608 at 0,276".
std::string box_text(const CropBox& box) {
    return std::to_string(box.w) + "x" + std::to_string(box.h) + " at " + std::to_string(box.x) + "," +
           std::to_string(box.y);
}

// The key for a file, or nothing when the file cannot be identified (then
// nothing is kept).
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
    if (info.format_name == "rawvideo") {  // the same file read at another --size has other pictures
        name += "|" + std::to_string(info.width) + "x" + std::to_string(info.height);
    }
    return AnswerKey{std::move(name), static_cast<long long>(stamp->size), stamp->modified_ns,
                     python_round(sampled_duration, 3), python_round(dark_limit, 6)};
}

std::optional<CropAnswer> held_crop_answer(const VideoInfo& info) {
    // (detect_crop's key: a video whose size changes keeps none)
    const std::optional<AnswerKey> key = info.scaled_to ? std::nullopt : answer_key(info, info.duration);
    return key ? answers().held(*key) : std::nullopt;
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
    // (detect_crop's key: a video whose size changes keeps none)
    const std::optional<AnswerKey> key = info.scaled_to ? std::nullopt : answer_key(info, info.duration);
    return key ? answers().kept(*key) : std::nullopt;
}

void forget_crop_answer(const VideoInfo& info) {
    // (a video whose size changes keeps no answer, but one found before it was seen to change may be kept)
    if (const std::optional<AnswerKey> key = answer_key(info, info.duration)) {
        answers().drop(*key);
    }
}

CropBox detect_crop(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel,
                    const std::optional<std::string>& hwaccel, const std::string& scale_algorithm) {
    const double sampled_duration = info.duration;  // the whole video: the runs give no limit
    // A video whose size changes is sampled scaled, and its box is not kept:
    // the key knows the file, not how its frames are scaled.
    const std::optional<AnswerKey> key =
        info.scaled_to ? std::nullopt : answer_key(info, sampled_duration);
    if (key) {
        if (const std::optional<CropBox> kept = answers().claim(*key, cancel)) {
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
        // Not kept when it was found from the GPU's pictures while its decoding was being found wrong: the run is
        // made again on the CPU, and finds it again there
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
    // Each video's previews run in turn, so this is two decoders, in about
    // half the time of one video after the other. Both are waited for before
    // anything is thrown: a cancel first, then the source's error.
    std::optional<CropBox> boxes[2];
    std::exception_ptr errors[2];
    const auto detect = [&](int index, const VideoInfo& info, const std::optional<std::string>& hwaccel) {
        try {
            boxes[index] = detect_crop(ffmpeg, info, cancel, hwaccel, scale_algorithm);
        } catch (...) {
            errors[index] = std::current_exception();
        }
    };
    std::thread reference([&] {
        app_log::set_thread_name("crop-reference");  // the thread's name in the log
        detect(0, source, source_hwaccel);
    });
    detect(1, distorted, distorted_hwaccel);
    reference.join();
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
