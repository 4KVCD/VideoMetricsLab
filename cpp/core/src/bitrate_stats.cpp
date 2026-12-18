#include "vml/bitrate_stats.h"

#include <cmath>

#include "vml/bitrate.h"

namespace vml {

namespace {

double tenths(double kbps) { return std::round(kbps * 10) / 10; }

// Reads a finite numeric field from `block`, or nullopt if missing/invalid.
std::optional<double> number_in(const nlohmann::json& block, const char* key) {
    const auto found = block.find(key);
    if (found == block.end() || !found->is_number()) {
        return std::nullopt;
    }
    const double value = found->get<double>();
    return std::isfinite(value) ? std::optional(value) : std::nullopt;
}

}  // namespace

BitrateStats bitrate_stats(const BitrateData& data) {
    return {data.duration(),           data.frame_count(),        data.total_bytes(),
            data.summary.average_kbps, data.summary.minimum_kbps, data.summary.maximum_kbps};
}

nlohmann::ordered_json bitrate_stats_json(const std::optional<BitrateStats>& stats) {
    if (!stats) {
        return nullptr;
    }
    return {{"duration_s", stats->duration_s},
            {"frames", stats->frames},
            {"bytes", stats->bytes},
            {"average_kbps", tenths(stats->average_kbps)},
            {"minimum_kbps", tenths(stats->minimum_kbps)},
            {"maximum_kbps", tenths(stats->maximum_kbps)}};
}

const std::vector<std::string>& bitrate_stats_keys() {
    static const std::vector<std::string> keys{"duration_s",   "frames",       "bytes",
                                               "average_kbps", "minimum_kbps", "maximum_kbps"};
    return keys;
}

std::optional<BitrateStats> bitrate_stats_from_json(const nlohmann::json& block) {
    if (!block.is_object()) {
        return std::nullopt;
    }
    const std::optional<double> duration = number_in(block, "duration_s");
    const std::optional<double> frames = number_in(block, "frames");
    const std::optional<double> bytes = number_in(block, "bytes");
    const std::optional<double> average = number_in(block, "average_kbps");
    const std::optional<double> minimum = number_in(block, "minimum_kbps");
    const std::optional<double> maximum = number_in(block, "maximum_kbps");
    if (!duration || !frames || !bytes || !average || !minimum || !maximum) {
        return std::nullopt;
    }
    return BitrateStats{*duration,
                        static_cast<long long>(std::llround(*frames)),
                        static_cast<long long>(std::llround(*bytes)),
                        *average,
                        *minimum,
                        *maximum};
}

}  // namespace vml
