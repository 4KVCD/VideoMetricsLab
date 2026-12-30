// Reading the tests' expected values (tests/reference: cpp/README.md says how they were made) and comparing numbers
// with them.
#pragma once

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/results.h"

namespace vml::test {

// An unexpected exception escapes to GoogleTest. A successful call fails even for an empty expected message.
template <class Error>
std::string rejection(const auto& action) {
    try {
        action();
    } catch (const Error& error) {
        return error.what();
    }
    ADD_FAILURE() << "expected an exception";
    return {};
}

// The JSON file of that name in tests/reference.
nlohmann::json load_reference(std::string_view file_name);

// A missing tail of historical examples must fail even when every remaining row agrees.
const nlohmann::json& rows(const nlohmann::json& reference, const char* section, std::size_t count);

namespace detail {
nlohmann::json load_rows(const char* file, std::size_t count);

// A fatal assertion ends just this example. Keep the section and zero-based index
// in every diagnostic, even when the fixture has no descriptive name.
void check_examples(const nlohmann::json& examples, const char* section, const auto& check) {
    for (std::size_t i = 0; i < examples.size(); ++i) {
        const auto& row = examples[i];
        const auto name = row.find("name");
        SCOPED_TRACE(::testing::Message() << section << "[" << i << "] " << (name == row.end() ? "" : name->dump()));
        EXPECT_NO_THROW(check(row));
    }
}

}  // namespace detail

void check_rows(const nlohmann::json& reference, const char* section, std::size_t count, const auto& check) {
    detail::check_examples(rows(reference, section, count), section, check);
}

void check_rows(const char* file, std::size_t count, const auto& check) {
    detail::check_examples(detail::load_rows(file, count), file, check);
}

std::optional<std::string> optional_text(const nlohmann::json& value);

// A number written by float.hex() ("0x1.7ap+6", "inf", "nan"). Only optional fields can be null.
double reference_number(const nlohmann::json& text);
std::optional<double> optional_number(const nlohmann::json& text);
std::vector<double> reference_numbers(const nlohmann::json& list);

// Whether `actual` is `expected`: the same number, NaN for NaN. On Windows, where the expected values were made, that
// means exactly; elsewhere, to 12 significant digits.
bool same_number(double expected, double actual);

// A result as the reference files describe it, its numbers written by
// float.hex().
ComparisonResult result_from(const nlohmann::json& data);

ScaleDirection reference_direction(const nlohmann::json& value);

// A crop box as it was written, [width, height, x, y]; null is none.
std::optional<CropBox> crop_from(const nlohmann::json& data);

// A provenance as provenance_to_dict writes it.
MetricProvenance provenance_from(const nlohmann::json& data);

// Scores written by float.hex(), as the 32-bit floats results keep them.
std::vector<float> floats_from(const nlohmann::json& list);

}  // namespace vml::test
