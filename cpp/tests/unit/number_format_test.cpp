#include "vml/number_format.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "reference.h"

namespace vml {
namespace {

// The text the CSV and JSON files hold must be Python's, character for
// character, on every system: the shortest digits of a number are the same
// everywhere, so this needs no tolerance.
TEST(NumberFormat, PythonTextAtEveryPrecision) {
    // One row per float. The fixed-precision columns are optional.
    const auto reference = test::load_reference("number_format.json");
    const auto digits = reference.at("decimals").get<std::vector<int>>();
    ASSERT_EQ(digits, (std::vector<int>{0, 1, 2, 3, 4, 6}));
    const auto& cases = reference.at("cases");
    ASSERT_EQ(cases.size(), 449u);
    std::size_t fixed = 0;
    for (const auto& row : cases) {
        SCOPED_TRACE(row.at(0).get<std::string>());
        const double value = test::reference_number(row.at(0)).value();
        EXPECT_EQ(python_repr(value), row.at(1).get<std::string>());
        if (row.size() == 2) continue;
        ASSERT_EQ(row.size(), digits.size() + 2);
        for (std::size_t i = 0; i < digits.size(); ++i) {
            EXPECT_EQ(format_fixed(value, digits[i]), row[i + 2].get<std::string>()) << digits[i] << " decimals";
        }
        ++fixed;
    }
    EXPECT_EQ(fixed, 355u);
}

}  // namespace
}  // namespace vml
