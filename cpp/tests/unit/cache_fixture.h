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
#include <share.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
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

string comparison_hash(const string& source, const string& test, const json& recipe);

MetricResultSet only_metric(const FrameMetricResult& frame);

Paths npz_files(const fs::path& directory);

inline void touch(const fs::path& path, string_view text) { test::write_fixture(path, text); }

inline void change_time(const fs::path& file, std::chrono::seconds delta) {
    fs::last_write_time(file, fs::last_write_time(file) + delta);
}

// Repeated edits by an outside writer. Read once and publish each revision with a distinct timestamp,
// even on filesystems where two quick writes land in the same tick. Only use when the app is a reader.
struct JsonEdits {
    fs::path file;
    json data = test::read_json(file);
    fs::file_time_type stamp = fs::last_write_time(file);

    void publish(const json& patch);
};

// copy_file preserves timestamps on Windows but may change them on macOS.
inline void copy_keeping_time(const fs::path& from, const fs::path& to) {
    fs::copy_file(from, to);
    fs::last_write_time(to, fs::last_write_time(from));
}

// Use the current identity, as the Bitrate tab does.
optional<SavedBitrate> saved_bitrate_of_file(const fs::path& base, const string& hash, const fs::path& path);

// Give the file a non-round NTFS/APFS timestamp, precise to 100 ns.
fs::file_time_type fine_time(const fs::path& file);

// Model a coarse clock rounded up by less than two seconds.
fs::file_time_type on_fat(fs::file_time_type time);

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

json metadata(const fs::path& file);

void patch_metadata(const fs::path& file, const std::function<void(json&)>& edit, fs::path out = {});

Specs another_display();

// A real folder per scenario. Strings{} saves the context and identities without any score archives.
// Leave edits unannounced by default, as when another process changes a file.
struct Cache : test::SavedScores {
    using SavedScores::SavedScores;
    fs::path source = folder / "s.mp4", distorted = folder / "t.mp4";
    fs::path root() const { return cache / "v2"; }
    fs::path index_path() const { return saved_index::file(cache); }
    std::pair<fs::path, fs::path> seed() const;

    MetricRequestSpec spec(const string& key) const { return required(request.metric(key), key); }
    FrameMetricResult frame(const string& key) const { return frame_of(result.metric_results, key); }
    fs::path store() const { return save("t.mp4"); }
    auto lookup() const { return load("t.mp4"); }
    MetricResultSet found() const { return lookup().value().first.metric_results; }
    auto list() const { return list_saved_comparisons(cache); }
    SavedComparison single() const;
    auto index() const { return saved_index::comparisons(cache).value(); }
    auto directory(const string& test, const string& ref = "s.mp4") const {
        return recipe_directory(cache, folder / ref, folder / test, request.recipe);
    }
    WrittenScores write(const Specs& specs) const;
    optional<OtherCvvdpScores> displays(const ComparisonRecipe& recipe, const StringSet& again = {}) const;
};

// The original Python metadata contains relative paths. Supply the real inputs separately to store_result.
struct LegacyPair : Cache {
    explicit LegacyPair(const char* name = "stored") : Cache(name, AllMetrics{}), stored(legacy_fixture().at(name)) {
        touch(source, "s");
        touch(distorted, "t");
    }
    const json& stored;
    fs::path copy_python_scores(const ComparisonRecipe& recipe) const;
    fs::path put(const fs::path& base, const ComparisonRecipe& recipe, const ComparisonResult& made,
                 const string& label = "t") const;
    optional<CachedComparison> read(const fs::path& base, const ComparisonRecipe& recipe, const StringSet& again = {}) const;
};

#ifdef _WIN32
// Deny other readers and writers until release, including on a failed assertion.
class HeldFile {
public:
    explicit HeldFile(const fs::path& file, int sharing = _SH_DENYRW);
    HeldFile(const HeldFile&) = delete;
    HeldFile& operator=(const HeldFile&) = delete;
    ~HeldFile() { release(); }
    bool open() const { return fd_ >= 0; }
    void release();

private:
    int fd_ = -1;
};
#endif
string save_test_bitrate(const Cache& scores, const fs::path& saved, const fs::path& video, long long bytes = 1000);

inline json identity_of(const fs::path& directory) { return test::read_json(directory / "identity.json"); }

// Test files contain "first packets/rest|container". A bare separator means raw pictures,
// and "!" simulates an unreadable stream. Remuxes change only the bytes after the separator.
optional<string> read_fixture_stream(const fs::path& file, int packets, const CancelToken&);

void expect_loaded(const optional<CachedComparison>& loaded, const json& expected, const string& label);

}  // namespace vml::cache_fixture
