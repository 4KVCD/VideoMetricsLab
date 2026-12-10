#include "saved_scores.h"

#include <fstream>

#include "vml/analysis_request.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"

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

}  // namespace vml::test
