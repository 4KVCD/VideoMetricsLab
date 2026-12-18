// String formatting/localization hook for English templates with `{field}` placeholders.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vml {

// Named placeholder values for `{field}` interpolation.
using WordingValue = std::variant<std::string, long long, double>;
using WordingValues = std::vector<std::pair<std::string, WordingValue>>;

// Translates an English template (matching GUI tr()) and substitutes `values`.
struct Wording {
    std::function<std::string(std::string_view english, const WordingValues& values)> text;
};

// Default English formatter (used by CLI), supporting Python-style placeholders
// ("{name}", "{name:,}", "{name:.1f}").
const Wording& english();

}  // namespace vml
