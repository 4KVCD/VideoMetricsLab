#include "cache_fixture.h"

namespace vml::cache_fixture {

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
