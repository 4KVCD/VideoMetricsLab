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
        const auto evaluation = gate_evaluation(video.checks);
        const char* verdict = !gate_passed(video.checks) ? "FAILED"
                              : evaluation == "none" ? "not evaluated"
                              : evaluation == "partial" ? "passed with skipped checks" : "passed";
        lines.push_back(video.name() + ": quality gate " + verdict);
        std::vector<std::vector<std::string>> rows{{"Rule", "Value", "Result"}};
        for (const GateCheck& check : video.checks) {
            std::string result = !check.passed ? "not evaluated" : *check.passed ? "passed" : "FAILED";
            if (check.coverage) {
                const auto& coverage = *check.coverage;
                const auto evaluated = coverage.conditions_evaluated;
                result += " (" + std::to_string(evaluated) + "/" +
                          std::to_string(evaluated + coverage.left_out.size()) + " conditions, " +
                          std::to_string(coverage.frames_evaluated) + " frames)";
            }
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
