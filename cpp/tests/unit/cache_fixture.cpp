#include "cache_fixture.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "vml/sha256.h"

namespace vml::cache_fixture {

string comparison_hash(const string& source, const string& test, const json& recipe) {
    const auto bytes = python_json_compact({{"source", source}, {"distorted", test}, {"recipe", recipe}});
    Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    return hash.hexdigest();
}

MetricResultSet only_metric(const FrameMetricResult& frame) {
    MetricResultSet metrics;
    metrics.add(frame);
    return metrics;
}

Paths npz_files(const fs::path& directory) {
    Paths files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() == ".npz") files.push_back(entry.path());
    }
    return files;
}

optional<SavedBitrate> saved_bitrate_of_file(const fs::path& base, const string& hash, const fs::path& path) {
    return load_saved_bitrate(base, hash, path, {file_identity(path)});
}

fs::file_time_type fine_time(const fs::path& file) {
    using Duration = fs::file_time_type::duration;
    const auto whole = std::chrono::time_point_cast<Duration>(
        std::chrono::floor<std::chrono::seconds>(fs::last_write_time(file)));
    const fs::file_time_type time =
        whole + std::chrono::duration_cast<Duration>(std::chrono::nanoseconds(123'456'700));
    fs::last_write_time(file, time);
    return time;
}

fs::file_time_type on_fat(fs::file_time_type time) {
    using Duration = fs::file_time_type::duration;
    return std::chrono::time_point_cast<Duration>(std::chrono::floor<std::chrono::seconds>(time)) +
           std::chrono::seconds(2);
}

json metadata(const fs::path& file) {
    return json::parse(npy_text_value(read_npz(file).value().at("metadata")).value());
}

void patch_metadata(const fs::path& file, const std::function<void(json&)>& edit, fs::path out) {
    auto arrays = read_npz(file).value();
    auto fields = json::parse(npy_text_value(arrays.at("metadata")).value());
    edit(fields);
    arrays["metadata"] = npy_text(fields.dump());
    test::write_verified_fixture(out.empty() ? file : out, npz_bytes({arrays.begin(), arrays.end()}));
}

Specs another_display() {
    const auto& stored = legacy_fixture().at("stored");
    auto display = test::cvvdp_from(stored);
    display.resize_to_display = !display.resize_to_display;
    return analysis_request(test::options_from(stored.at("options")), {"cvvdp"}, {}, display, {}, {}).metrics;
}

string save_test_bitrate(const Cache& scores, const fs::path& saved, const fs::path& video, long long bytes) {
    const auto hash = saved_content_hash(saved, false);
    SavedBitrate bitrate;
    bitrate.info.path = video;
    bitrate.data = bitrate_data(video, {0.0}, {1 / 24.0}, {bytes}, {true});
    save_bitrate(scores.cache, hash, bitrate);
    return hash;
}

optional<string> read_fixture_stream(const fs::path& file, int packets, const CancelToken&) {
    std::ifstream in(file, std::ios::binary);
    string stream;
    if (!std::getline(in, stream, '|') || stream == "!") return nullopt;
    return packets > 0 ? stream.substr(0, stream.find('/')) : stream;
}

void JsonEdits::publish(const json& patch) {
    data.merge_patch(patch);
    test::write_verified_fixture(file, data.dump());
    fs::last_write_time(file, stamp += 1s);
}

std::pair<fs::path, fs::path> Cache::seed() const {
    const std::pair saved{save("a.mp4"), save("b.mp4")};
    EXPECT_EQ(list_saved_comparisons(cache).size(), 2U);
    return saved;
}

SavedComparison Cache::single() const {
    const auto rows = list();
    EXPECT_EQ(rows.size(), 1U);
    return rows.at(0);
}

WrittenScores Cache::write(const Specs& specs) const {
    WrittenScores files;
    store_result(cache, source, distorted, request.recipe, result, "t", specs, &files);
    return files;
}

optional<OtherCvvdpScores> Cache::displays(const ComparisonRecipe& recipe, const StringSet& again) const {
    return lookup_with_displays(cache, source, distorted, {recipe, another_display(), {}}, {}, again);
}

fs::path LegacyPair::copy_python_scores(const ComparisonRecipe& recipe) const {
    const auto path = recipe_directory(cache, source, distorted, recipe);
    fs::create_directories(path);
    fs::copy(fs::path(VML_REFERENCE_DIR) / "metric_cache", path);
    return path;
}

fs::path LegacyPair::put(const fs::path& base, const ComparisonRecipe& recipe, const ComparisonResult& made,
             const string& label) const {
    return store_result(base, source, distorted, recipe, made, label, request.metrics);
}

optional<CachedComparison> LegacyPair::read(const fs::path& base, const ComparisonRecipe& recipe, const StringSet& again) const {
    return load_result(base, source, distorted, recipe, request.metrics, request.metric_backends, {}, again);
}

#ifdef _WIN32
HeldFile::HeldFile(const fs::path& file, int sharing) {
    if (_wsopen_s(&fd_, file.c_str(), _O_RDONLY | _O_BINARY, sharing, 0)) fd_ = -1;
}

void HeldFile::release() {
    if (open()) _close(std::exchange(fd_, -1));
}
#endif

// Each YUV score also exposes Y under the plain metric key.
void expect_loaded(const optional<CachedComparison>& loaded, const json& expected, const string& label) {
    if (expected.empty()) {
        EXPECT_FALSE(loaded.has_value());
        return;
    }
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->second, label);
    const MetricResultSet& results = loaded->first.metric_results;
    std::size_t luma_planes = 0;
    for (const string& key : results.keys()) {
        if (const string plain(saved_as(key)); plain != key) {
            SCOPED_TRACE(key);
            EXPECT_EQ(frame_of(results, key).values, frame_of(results, plain).values);
            ++luma_planes;
        }
    }
    ASSERT_EQ(results.keys().size(), expected.size() + luma_planes);
    for (const json& metric : expected) {
        const string key = metric.at("key");
        SCOPED_TRACE(key);
        const auto check_series = [&](const auto* actual) {
            ASSERT_NE(actual, nullptr);
            const auto& made = actual->provenance;
            const auto wanted = test::provenance_from(metric.at("provenance"));
            EXPECT_EQ(made.implementation, wanted.implementation);
            EXPECT_EQ(made.implementation_version, wanted.implementation_version);
            EXPECT_EQ(made.compute_backend, wanted.compute_backend);
            EXPECT_EQ(made.implementation_compatibility_id, wanted.implementation_compatibility_id);
            EXPECT_EQ(made.parameters, wanted.parameters);
            if constexpr (requires { actual->score; }) {
                EXPECT_EQ(actual->score, test::reference_number(metric.at("score")));
                if (!metric.contains("values")) {  // Legacy CVVDP with a pooled score only.
                    EXPECT_TRUE(actual->frame.empty());
                    EXPECT_TRUE(actual->time.empty());
                    EXPECT_TRUE(actual->values.empty());
                    return;
                }
            }
            EXPECT_EQ(actual->frame, metric.at("frame").get<vector<int>>());
            EXPECT_EQ(actual->time, test::reference_numbers(metric.at("time")));
            EXPECT_EQ(actual->values, test::floats_from(metric.at("values")));
        };
        if (metric.at("kind") == "sequence") check_series(results.sequence(key));
        else check_series(results.frame(key));
    }
}

}  // namespace vml::cache_fixture
