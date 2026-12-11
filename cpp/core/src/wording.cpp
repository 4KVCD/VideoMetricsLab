#include "vml/wording.h"

#include <algorithm>
#include <cstddef>

#include "vml/number_format.h"

namespace vml {

namespace {

// `english` with its {fields} filled from `values`, as Python's str.format
// fills them: "{name}", "{name:,}" for a whole number with its thousands
// grouped, and "{name:.Nf}" for a number with N decimals.
std::string filled(std::string_view english, const WordingValues& values) {
    std::string out;
    std::size_t at = 0;
    while (at < english.size()) {
        const char c = english[at];
        if ((c == '{' || c == '}') && at + 1 < english.size() && english[at + 1] == c) {
            out += c;
            at += 2;
            continue;
        }
        const std::size_t close = c == '{' ? english.find('}', at) : std::string_view::npos;
        if (close == std::string_view::npos) {
            out += c;
            ++at;
            continue;
        }
        const std::string_view field = english.substr(at + 1, close - at - 1);
        const std::size_t colon = field.find(':');
        const std::string_view name = field.substr(0, colon);
        const std::string_view spec = colon == std::string_view::npos ? std::string_view() : field.substr(colon + 1);
        const auto found = std::find_if(values.begin(), values.end(),
                                        [name](const auto& value) { return value.first == name; });
        if (found == values.end()) {
            out += english.substr(at, close - at + 1);
        } else if (const auto* text = std::get_if<std::string>(&found->second)) {
            out += *text;
        } else if (const auto* number = std::get_if<long long>(&found->second)) {
            out += spec == "," ? with_thousands(*number) : std::to_string(*number);
        } else if (spec.size() >= 3 && spec.front() == '.' && spec.back() == 'f') {
            const int decimals = std::stoi(std::string(spec.substr(1, spec.size() - 2)));
            out += format_fixed(std::get<double>(found->second), decimals);
        } else {
            out += python_repr(std::get<double>(found->second));
        }
        at = close + 1;
    }
    return out;
}

}  // namespace

const Wording& english() {
    static const Wording wording{
        [](std::string_view text, const WordingValues& values) { return filled(text, values); },
    };
    return wording;
}

}  // namespace vml
