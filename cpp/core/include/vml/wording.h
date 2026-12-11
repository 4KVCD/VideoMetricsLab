// How an English text with {fields} is put into words: as the command line shows it, or in the window's language.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vml {

// A value for a text's {field}: text, a whole number, or a number with a fraction; and a text's values, by their
// fields' names.
using WordingValue = std::variant<std::string, long long, double>;
using WordingValues = std::vector<std::pair<std::string, WordingValue>>;

// `text` gives an English text, with its {fields} as the Python app's tr() takes it, in the reader's language with the
// fields filled from `values`.
struct Wording {
    std::function<std::string(std::string_view english, const WordingValues& values)> text;
};

// The English, as the command line shows it: each text as it is, its fields filled in as Python's str.format fills them
// ("{name}", "{name:,}", "{name:.1f}").
const Wording& english();

}  // namespace vml
