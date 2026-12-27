#include "saved_scores.h"

#include <algorithm>
#include <chrono>
#include <fstream>

#include "reference.h"
#include "vml/file_fingerprint.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "vml/saved_index.h"

namespace vml::test {

std::filesystem::path save(const std::filesystem::path& cache, const ComparisonResult& result,
                           const std::string& label) {
    for (const std::filesystem::path& file : {result.source, result.distorted}) {
        if (!std::filesystem::exists(file)) {
            std::ofstream(file, std::ios::binary) << platform::path_text(file.filename());
        }
    }
    const AnalysisRequest request = analysis_request(VmafOptions{}, result.metric_results.keys(), {}, CvvdpSettings{},
                                                     VideoInfo{}, VideoInfo{});
    return store_result(cache, result.source, result.distorted, request.recipe, result, label, request.metrics);
}

const nlohmann::json& legacy_fixture() {
    static const auto data = load_reference("metric_cache.json");
    return data;
}

VmafOptions options_from(const nlohmann::json& fields) {
    VmafOptions options;
    options.n_subsample = fields.at("n_subsample").get<int>();
    options.model_choice = fields.at("model_choice").get<std::string>();
    options.model_choice_v1 = fields.at("model_choice_v1").get<std::string>();
    options.crop_mode = fields.at("crop_mode") == "none"     ? CropMode::none
                        : fields.at("crop_mode") == "source" ? CropMode::source_only
                                                             : CropMode::automatic;
    options.scale_direction = fields.at("scale_direction") == "distorted_to_source" ? ScaleDirection::distorted_to_source
                                                                                    : ScaleDirection::source_to_distorted;
    options.scale_algorithm = fields.at("scale_algorithm").get<std::string>();
    options.range_end = static_cast<long long>(*reference_number(fields.at("duration_limit")));
    if (const nlohmann::json& target = fields.at("resample_test"); !target.is_null()) {
        options.resample_test = ResampleTarget{target.at("width"), target.at("label")};
    }
    options.devices.set_all(
        device_of_build(vship_build_from(fields.value("vship_build", std::string("vship-fast")))));
    return options;
}

CvvdpSettings cvvdp_from(const nlohmann::json& item) {
    return item.at("cvvdp").is_null() ? CvvdpSettings{} : CvvdpSettings::from_parameters(item.at("cvvdp"));
}

AnalysisRequest request_from(const nlohmann::json& item) {
    const std::vector<std::string> keys = item.at("metrics");
    const MetricBackends backends = item.at("backends");
    return analysis_request(options_from(item.at("options")), keys, backends, cvvdp_from(item), VideoInfo{},
                            VideoInfo{});
}

SavedScores::SavedScores(std::string_view example, AllMetrics) {
    const auto& stored = legacy_fixture().at(example);
    if (example == "stored") {
        // Each test can edit its own copies. Only the immutable metric series are shared.
        static const auto original_request = request_from(stored);
        static const auto original_result = result_from(stored.at("result"));
        request = original_request;
        result = original_result;
    } else {
        request = request_from(stored);
        result = result_from(stored.at("result"));
    }
}

SavedScores::SavedScores(const std::vector<std::string>& metrics) : SavedScores("stored", AllMetrics{}) {
    std::erase_if(request.metrics, [&metrics](const MetricRequestSpec& spec) {
        return std::find(metrics.begin(), metrics.end(), spec.key) == metrics.end();
    });
}

std::filesystem::path SavedScores::save(const std::string& test, const std::string& reference,
                                        const std::string& label) const {
    for (const std::string& name : {reference, test}) {
        if (!std::filesystem::exists(folder / name)) {
            folder.write(name, name);
        }
    }
    ComparisonResult saved = result;
    saved.source = folder / reference;
    saved.distorted = folder / test;
    return store_result(cache, saved.source, saved.distorted, request.recipe, saved, label.empty() ? test : label,
                        request.metrics);
}

std::optional<std::pair<ComparisonResult, std::string>> SavedScores::load(const std::string& test,
                                                                          const std::string& reference,
                                                                          StreamReads* reads) const {
    return load_result(cache, folder / reference, folder / test, request.recipe, request.metrics,
                       request.metric_backends, {}, {}, reads);
}

nlohmann::json read_json(const std::filesystem::path& file) {
    return nlohmann::json::parse(platform::read_file(file).value());
}

void edit_json(const std::filesystem::path& file, const std::function<void(nlohmann::json&)>& change) {
    nlohmann::json data = read_json(file);
    change(data);
    const std::filesystem::file_time_type before = std::filesystem::last_write_time(file);
    std::ofstream(file, std::ios::binary) << data.dump();
    std::filesystem::last_write_time(file, before + std::chrono::seconds(1));
}

void remove_index(const std::filesystem::path& cache) {
    for (const char* journal : {"", "-wal", "-shm", "-journal"}) {
        std::filesystem::path file = saved_index::file(cache);
        std::filesystem::remove(file += journal);
    }
}

FingerprintersOff::~FingerprintersOff() {
    set_video_fingerprinter(nullptr);
    set_stream_fingerprinter(nullptr);
}

}  // namespace vml::test
