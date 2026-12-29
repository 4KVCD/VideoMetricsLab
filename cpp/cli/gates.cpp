#include "gates.h"

#include <cmath>
#include <optional>

#include "test_video.h"
#include "vml/number_format.h"
#include "vml/text_table.h"

namespace vml::cli {

namespace {

std::string value_text(const std::optional<double>& value) {
    if (!value) {
        return "-";
    }
    if (std::isinf(*value)) {
        return *value > 0 ? "inf" : "-inf";
    }
    return format_general(*value, 6);
}

}  // namespace

GateVideo gate_video(const TestVideo& video) {
    return GateVideo{video.result ? &*video.result : nullptr, video.error, video.failures, video.not_applicable};
}

std::string gate_text(const std::vector<TestVideo>& videos) {
    std::vector<std::string> lines;
    for (const TestVideo& video : videos) {
        if (video.checks.empty()) {
            continue;
        }
        lines.emplace_back("");
        lines.push_back(video.name() + ": quality gate " + (gate_passed(video.checks) ? "passed" : "FAILED"));
        std::vector<std::vector<std::string>> rows{{"Rule", "Value", "Result"}};
        for (const GateCheck& check : video.checks) {
            const std::string result = !check.passed ? "not applicable" : *check.passed ? "passed" : "FAILED";
            rows.push_back({check.label(), value_text(check.value),
                            check.why.empty() ? result : result + ": " + check.why});
        }
        add_table(lines, rows, true);
    }
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

}  // namespace vml::cli
