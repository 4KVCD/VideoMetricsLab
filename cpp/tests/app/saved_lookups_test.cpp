// The window's saved-score lookups (saved_lookups.h): whose answers still
// apply, and which rows are asked about again.
#include <gtest/gtest.h>

#include <filesystem>
#include <vector>

#include "saved_lookups.h"

namespace vml::app {
namespace {

using Paths = std::vector<std::filesystem::path>;

// Lookups started, kept instead of run, so a test gives their answers and
// ends them.
struct Started {
    LookupAnswers answers;
    std::function<void()> finished;
    CancelToken cancel;
};

class SavedLookupsTest : public ::testing::Test {
protected:
    // A lookup of `paths` whose saved scores found are counted in `found`,
    // and whose ends go to `ends`.
    void look_up(const Paths& paths) {
        lookups.look_up({}, paths, {.saved_found = [this](const SavedScoresFound&) { ++found; }},
                        [this](bool was_current) { ends.push_back(was_current); });
    }

    std::vector<Started> started;
    SavedLookups lookups{[this](SavedScoresLookup, LookupAnswers answers, std::function<void()> finished) {
        started.push_back({std::move(answers), std::move(finished), CancelToken()});
        return started.back().cancel;
    }};
    int found = 0;
    std::vector<bool> ends;
};

TEST_F(SavedLookupsTest, AReplacedLookupsAnswersAreRefusedAndItsRowsAskedAgain) {
    look_up({"a.mkv", "b.mkv"});
    EXPECT_TRUE(lookups.looking_up());
    EXPECT_EQ(lookups.interrupt(), (Paths{"a.mkv", "b.mkv"}));
    EXPECT_TRUE(started[0].cancel.cancelled());
    EXPECT_FALSE(lookups.looking_up());  // a run does not wait for it
    look_up({"a.mkv"});
    started[0].answers.saved_found({});  // posted before its cancel
    started[1].answers.saved_found({});
    EXPECT_EQ(found, 1);
    started[0].finished();  // a cancelled lookup's end still comes, and does not end the current one
    EXPECT_TRUE(lookups.looking_up());
    started[1].finished();
    EXPECT_FALSE(lookups.looking_up());
    EXPECT_EQ(ends, (std::vector<bool>{false, true}));
}

TEST_F(SavedLookupsTest, AStreamCheckTakesTheCurrentLookupsDueRowsAndIsRefusedOnceInterrupted) {
    look_up({"a.mkv"});
    EXPECT_EQ(lookups.interrupt(), (Paths{"a.mkv"}));
    started[0].answers.stream_check_wanted("old.mkv");  // for a lookup replaced: not due
    look_up({"a.mkv"});
    started[1].answers.stream_check_wanted("c.mkv");
    started[1].finished();
    EXPECT_EQ(lookups.take_stream_check_due(), (Paths{"c.mkv"}));
    EXPECT_FALSE(lookups.stream_check_due());

    int shown = 0;
    lookups.check_streams({}, {"c.mkv"}, {.stream_check_started = [&](const QString&) { ++shown; }},
                          [this](bool was_current) { ends.push_back(was_current); });
    EXPECT_TRUE(lookups.stream_checking());
    // With nothing else under way, an interrupt still refuses its answers,
    // and asks its rows again.
    EXPECT_EQ(lookups.interrupt(), (Paths{"c.mkv"}));
    started[2].answers.stream_check_started("c.mkv");
    EXPECT_EQ(shown, 0);
    EXPECT_FALSE(lookups.stream_checking());
}

TEST_F(SavedLookupsTest, CancellingTheStreamCheckForgetsTheDueRows) {
    look_up({"a.mkv"});
    started[0].answers.stream_check_wanted("c.mkv");
    lookups.cancel_stream_check();  // a run calculates them
    EXPECT_FALSE(lookups.stream_check_due());
    EXPECT_TRUE(lookups.looking_up());  // the rows' lookup goes on
}

TEST_F(SavedLookupsTest, ALookupStartedFromAnEndIsTheCurrentOne) {
    // The window's end handlers start the next lookup (a run's, the rows read
    // meanwhile): the end is taken in first.
    lookups.look_up({}, {"a.mkv"}, {}, [this](bool was_current) {
        ends.push_back(was_current);
        look_up({"b.mkv"});
    });
    started[0].finished();
    EXPECT_TRUE(lookups.looking_up());
    started[1].finished();
    EXPECT_FALSE(lookups.looking_up());
    EXPECT_EQ(ends, (std::vector<bool>{true, true}));
}

}  // namespace
}  // namespace vml::app
