// Comparisons in a saved scores' folder, as the app saves them.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "test_scopes.h"
#include "vml/analysis_request.h"
#include "vml/cvvdp.h"
#include "vml/metric_cache.h"
#include "vml/results.h"

namespace vml::test {

// `result` saved in `cache` under `label`, with the options a new video has.
// Its two files are made where they are not there: each is told by what is in
// it. The folder it was saved in.
std::filesystem::path save(const std::filesystem::path& cache, const ComparisonResult& result,
                           const std::string& label);

// What a comparison of metric_cache.json was asked for: its options, its
// CVVDP settings (the default ones where it has none), and all of it.
const nlohmann::json& legacy_fixture();
VmafOptions options_from(const nlohmann::json& fields);
CvvdpSettings cvvdp_from(const nlohmann::json& item);
AnalysisRequest request_from(const nlohmann::json& item);

// A temporary folder with a cache in it, and a comparison (metric_cache.json's "stored") to save there, for as many
// files as a test needs. With VMAF alone, as each score saved is a file written (a few ms on Windows): a test that
// needs another metric, or several, names them (it has vmaf, psnr, ssimulacra2 and cvvdp).
struct SavedScores {
    explicit SavedScores(const std::vector<std::string>& metrics = {"vmaf"});

    // Saves `result` for the files of those names in `folder`, each made where
    // it is not there (it holds its name), labelled with the test video's name
    // where no label is given. The folder it was saved in.
    std::filesystem::path save(const std::string& test, const std::string& reference = "s.mp4",
                               const std::string& label = {}) const;
    // What a run on those two files finds, and its label.
    std::optional<std::pair<ComparisonResult, std::string>> load(const std::string& test,
                                                                 const std::string& reference = "s.mp4",
                                                                 StreamReads* reads = nullptr) const;

    Folder folder;
    std::filesystem::path cache = folder / "cache";
    // A test may change these two before it saves or loads.
    AnalysisRequest request;
    ComparisonResult result;

protected:
    // Load a complete example, including every metric in its request.
    struct AllMetrics {};
    SavedScores(std::string_view example, AllMetrics);
};

nlohmann::json read_json(const std::filesystem::path& file);
// Changes a JSON file as a person or another program would: this app is not
// told. Its time is then a second on, as a file written twice within one tick
// of the clock files are stamped from (about 16 ms on Windows) keeps its time.
void edit_json(const std::filesystem::path& file, const std::function<void(nlohmann::json&)>& change);

// Deletes the index of `cache`'s saved results, with its journals.
void remove_index(const std::filesystem::path& cache);

// Both fingerprinters off at the end of the test that set one, however it
// ends: they are the whole program's, and after a failed ASSERT one that
// holds the test's own variables was called by the tests after it. Declared
// after what they hold.
struct FingerprintersOff {
    FingerprintersOff() = default;
    ~FingerprintersOff();
    FingerprintersOff(const FingerprintersOff&) = delete;
    FingerprintersOff& operator=(const FingerprintersOff&) = delete;
};

}  // namespace vml::test
