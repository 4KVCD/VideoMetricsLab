// Shared saved-score test files and helpers. Individual scenarios live with their tests.
#pragma once
#include "../device_groups.h"
#include "vml/metric_cache.h"
#include "vml/colour.h"
#include "vml/cvvdp.h"
#include "vml/film_grain_detect.h"
#include "vml/metrics.h"

#include <gtest/gtest.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "folder_edit.h"
#include "known_files.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "reference.h"
#include "saved.h"
#include "saved_identity.h"
#include "saved_scores.h"
#include "score_validity.h"
#include "test_scopes.h"
#include "vml/build_info.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_choice.h"
#include "vml/npz.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/result_json.h"
#include "vml/saved_index.h"
#include "vml/saved_results.h"
#include "vml/bitrate_store.h"
#include "vml/file_fingerprint.h"
#include "vml/score_identity.h"
#include "vml/settings.h"
#include "vml/sha256.h"

namespace vml::cache_fixture {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace std::chrono_literals;
using std::nullopt;
using std::optional;
using std::string;
using std::string_view;
using std::vector;
using Paths = vector<fs::path>;
using Specs = vector<MetricRequestSpec>;
using StringSet = std::set<string>;
using Strings = vector<string>;

using test::legacy_fixture;

inline string comparison_hash(const string& source, const string& test, const json& recipe) {
    const auto bytes = python_json_compact({{"source", source}, {"distorted", test}, {"recipe", recipe}});
    Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    return hash.hexdigest();
}

inline MetricResultSet only_metric(const FrameMetricResult& frame) {
    MetricResultSet metrics;
    metrics.add(frame);
    return metrics;
}

inline std::size_t loaded_metric_count(const optional<CachedComparison>& loaded) {
    return loaded ? loaded->first.metric_results.keys().size() : 0U;
}

inline Paths npz_files(const fs::path& directory) {
    Paths files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() == ".npz") files.push_back(entry.path());
    }
    return files;
}

inline void touch(const fs::path& path, const string& text) { std::ofstream(path, std::ios::binary) << text; }

inline void change_time(const fs::path& file, std::chrono::seconds delta) {
    fs::last_write_time(file, fs::last_write_time(file) + delta);
}

// Repeated edits by an outside writer. Read once and publish each revision with a distinct timestamp,
// even on filesystems where two quick writes land in the same tick. Only use when the app is a reader.
struct JsonEdits {
    fs::path file;
    json data = test::read_json(file);
    fs::file_time_type stamp = fs::last_write_time(file);

    void publish(const json& patch) {
        data.merge_patch(patch);
        std::ofstream out(file, std::ios::binary);
        out << data.dump();
        out.close();
        if (!out) throw std::runtime_error("Cannot write " + platform::path_text(file));
        fs::last_write_time(file, stamp += 1s);
    }
};


// copy_file preserves timestamps on Windows but may change them on macOS.
inline void copy_keeping_time(const fs::path& from, const fs::path& to) {
    fs::copy_file(from, to);
    fs::last_write_time(to, fs::last_write_time(from));
}

// Use the current identity, as the Bitrate tab does.
inline optional<SavedBitrate> saved_bitrate_of_file(const fs::path& base, const string& hash, const fs::path& path) {
    return load_saved_bitrate(base, hash, path, {file_identity(path)});
}

// Give the file a non-round NTFS/APFS timestamp, precise to 100 ns.
inline fs::file_time_type fine_time(const fs::path& file) {
    using Duration = fs::file_time_type::duration;
    const auto whole = std::chrono::time_point_cast<Duration>(
        std::chrono::floor<std::chrono::seconds>(fs::last_write_time(file)));
    const fs::file_time_type time =
        whole + std::chrono::duration_cast<Duration>(std::chrono::nanoseconds(123'456'700));
    fs::last_write_time(file, time);
    return time;
}

// `time` as a FAT disk keeps it: up to the next whole 2 s.
inline fs::file_time_type on_fat(fs::file_time_type time) {
    using Duration = fs::file_time_type::duration;
    return std::chrono::time_point_cast<Duration>(std::chrono::floor<std::chrono::seconds>(time)) +
           std::chrono::seconds(2);
}

template<class T>
const T& required(const T* value, string_view key) {
    if (!value) throw std::runtime_error("Missing metric: " + string(key));
    return *value;
}

inline FrameMetricResult frame_of(const MetricResultSet& scores, const string& key) {
    return required(scores.frame(key), key);
}

inline SequenceMetricResult sequence_of(const MetricResultSet& scores) {
    return required(scores.sequence("cvvdp"), "cvvdp");
}

inline json metadata(const fs::path& file) {
    return json::parse(npy_text_value(read_npz(file).value().at("metadata")).value());
}

inline void patch_metadata(const fs::path& file, const std::function<void(json&)>& edit, fs::path out = {}) {
    auto arrays = read_npz(file).value();
    auto fields = json::parse(npy_text_value(arrays.at("metadata")).value());
    edit(fields);
    arrays["metadata"] = npy_text(fields.dump());
    touch(out.empty() ? file : out, npz_bytes({arrays.begin(), arrays.end()}));
}

inline Specs another_display() {
    const auto& stored = legacy_fixture().at("stored");
    auto display = test::cvvdp_from(stored);
    display.resize_to_display = !display.resize_to_display;
    return analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {}, display, {}, {}).metrics;
}

// A real folder per scenario. Strings{} saves the context and identities without any score archives.
// Leave edits unannounced by default, as when another process changes a file.
struct Cache : test::SavedScores {
    using SavedScores::SavedScores;
    fs::path source = folder / "s.mp4", distorted = folder / "t.mp4";
    fs::path root() const { return cache / "v2"; }
    fs::path index_path() const { return saved_index::file(cache); }
    std::pair<fs::path, fs::path> seed() const {
        const std::pair saved{save("a.mp4"), save("b.mp4")};
        EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
        return saved;
    }

    MetricRequestSpec spec(const string& key) const { return required(request.metric(key), key); }
    FrameMetricResult frame(const string& key) const { return frame_of(result.metric_results, key); }
    fs::path store() const { return save("t.mp4"); }
    auto lookup() const { return load("t.mp4"); }
    MetricResultSet found() const { return lookup().value().first.metric_results; }
    auto list() const { return list_saved_comparisons(cache); }
    SavedComparison single() const {
        const auto rows = list();
        EXPECT_EQ(rows.size(), 1U);
        return rows.at(0);
    }
    auto index() const { return saved_index::comparisons(cache).value(); }
    auto directory(const string& test, const string& ref = "s.mp4") const {
        return recipe_directory(cache, folder / ref, folder / test, request.recipe);
    }
    WrittenScores write(const Specs& specs) const {
        WrittenScores files;
        store_result(cache, source, distorted, request.recipe, result, "t", specs, &files);
        return files;
    }
    auto displays(const ComparisonRecipe& recipe, const StringSet& again = {}) const {
        return lookup_with_displays(cache, source, distorted, {recipe, another_display(), {}}, {}, again);
    }
};

// The original Python metadata contains relative paths. Supply the real inputs separately to store_result.
struct LegacyPair : Cache {
    explicit LegacyPair(const char* name = "stored") : Cache(name, AllMetrics{}), stored(legacy_fixture().at(name)) {
        touch(source, "s");
        touch(distorted, "t");
    }
    const json& stored;
    fs::path copy_python_scores(const ComparisonRecipe& recipe) const {
        const auto path = recipe_directory(cache, source, distorted, recipe);
        fs::create_directories(path);
        fs::copy(fs::path(VML_REFERENCE_DIR) / "metric_cache", path);
        return path;
    }
    fs::path put(const fs::path& base, const ComparisonRecipe& recipe, const ComparisonResult& made,
                 const string& label = "t") const {
        return store_result(base, source, distorted, recipe, made, label, request.metrics);
    }
    auto read(const fs::path& base, const ComparisonRecipe& recipe, const StringSet& again = {}) const {
        return load_result(base, source, distorted, recipe, request.metrics, request.metric_backends, {}, again);
    }
};

#ifdef _WIN32
// Deny other readers and writers until release, including on a failed assertion.
class HeldFile {
public:
    explicit HeldFile(const fs::path& file, int sharing = _SH_DENYRW) {
        if (_wsopen_s(&fd_, file.c_str(), _O_RDONLY | _O_BINARY, sharing, 0)) fd_ = -1;
    }
    HeldFile(const HeldFile&) = delete;
    HeldFile& operator=(const HeldFile&) = delete;
    ~HeldFile() { release(); }
    bool open() const { return fd_ >= 0; }
    void release() {
        if (open()) _close(std::exchange(fd_, -1));
    }

private:
    int fd_ = -1;
};
#endif
inline string save_test_bitrate(const Cache& scores, const fs::path& saved, const fs::path& video, long long bytes = 1000) {
    const auto hash = saved_content_hash(saved, false);
    SavedBitrate bitrate;
    bitrate.info.path = video;
    bitrate.data = bitrate_data(video, {0.0}, {1 / 24.0}, {bytes}, {true});
    save_bitrate(scores.cache, hash, bitrate);
    return hash;
}

inline json identity_of(const fs::path& directory) { return test::read_json(directory / "identity.json"); }

// Test files contain "first packets/rest|container". A bare separator means raw pictures,
// and "!" simulates an unreadable stream. Remuxes change only the bytes after the separator.
inline optional<string> read_fixture_stream(const fs::path& file, int packets, const CancelToken&) {
    std::ifstream in(file, std::ios::binary);
    string stream;
    if (!std::getline(in, stream, '|') || stream == "!") return nullopt;
    return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
}

void expect_loaded(const optional<CachedComparison>& loaded, const json& expected, const string& label);

}  // namespace vml::cache_fixture
