// Case and surrounding space ignored as the window's Qt ignores them
// (text_case.h), and Saved Results' Filter by that rule (saved_results.h).
#include "vml/text_case.h"
#include "vml/saved_results.h"

#include <gtest/gtest.h>

#include <string>

namespace vml {
namespace {

TEST(TextCase, FoldsCaseByUnicodesTableAndKeepsWhatIsNotUtf8) {
    EXPECT_EQ(case_folded("Live-Action Ending.MKV"), "live-action ending.mkv");
    EXPECT_EQ(case_folded("\xC3\x89t\xC3\xA9"), "\xC3\xA9t\xC3\xA9");                // Été
    EXPECT_EQ(case_folded("\xCE\xA3\xCF\x82\xCF\x83"), "\xCF\x83\xCF\x83\xCF\x83");  // Σςσ: all σ
    EXPECT_EQ(case_folded("\xC3\x9F"), "\xC3\x9F");                                  // ß: simple folding keeps it
    EXPECT_EQ(case_folded("\xF0\x90\x90\x80"), "\xF0\x90\x90\xA8");                  // Deseret, 4 bytes
    EXPECT_EQ(case_folded("A\xFF"
                          "B\xC3"),
              "a\xFF"
              "b\xC3");                              // not UTF-8: kept
    EXPECT_EQ(case_folded("\xC1\x81"), "\xC1\x81");  // an overlong 'A': kept
}

TEST(TextCase, TrimsWhatQtCallsSpace) {
    EXPECT_EQ(without_surrounding_space(" \t anime \r\n"), "anime");
    EXPECT_EQ(without_surrounding_space("\xE3\x80\x80"
                                        "a b\xC2\xA0"),
              "a b");  // ideographic space, no-break space
    EXPECT_EQ(without_surrounding_space("\xE2\x80\x8B"
                                        "a"),
              "\xE2\x80\x8B"
              "a");  // a zero-width space is not space
    EXPECT_EQ(without_surrounding_space("  "), "");
}

TEST(TextCase, SavedFilterIgnoresSpaceAndCaseOnEveryOs) {
    SavedComparison comparison;
    comparison.label = "\xC3\x89t\xC3\xA9 encode";
    comparison.source = "refs/Crowd_Run.y4m";
    EXPECT_TRUE(SavedFilter("  \xC3\xA9T\xC3\x89 ").matches(comparison));
    EXPECT_TRUE(SavedFilter("crowd_RUN").matches(comparison));
    EXPECT_TRUE(SavedFilter(" ").matches(comparison));  // no text: every one
    EXPECT_FALSE(SavedFilter("winter").matches(comparison));
#ifdef __APPLE__
    comparison.label = "e\xCC\x81t\xC3\xA9";  // a decomposed "Été" lower-cased, as an HFS+ name
    EXPECT_TRUE(SavedFilter("\xC3\x89T\xC3\x89").matches(comparison));
#endif
}

}  // namespace
}  // namespace vml
