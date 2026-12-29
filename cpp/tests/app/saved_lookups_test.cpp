// The window's saved-score lookups (saved_lookups.h): whose answers still
// apply, and which rows are asked about again.
#include <QCoreApplication>
#include <QEvent>

#include <gtest/gtest.h>

#include <deque>
#include <filesystem>
#include <utility>
#include <vector>

#include "saved_lookups.h"
#include "saved_scores.h"

namespace vml::app {
namespace {

using Paths = std::vector<std::filesystem::path>;

SavedScoresLookup request(const Paths& paths, bool streams = false) {
    SavedScoresLookup lookup;
    lookup.whole_streams = streams;
    for (const auto& path : paths) lookup.rows.emplace_back().path = path;
    return lookup;
}

TEST(SavedScoresLookup, CancelledLookupPostsNoScoresForAnOtherwiseMatchingRow) {
    const test::SavedScores saved;
    saved.save("a.mkv");
    const auto file = saved.folder / "a.mkv";
    const SavedScoresLookup lookup{saved.cache, saved.folder / "s.mp4", false, {{file, file, saved.request, {}, {}}}};
    BackgroundTasks tasks;
    Paths found;
    const LookupAnswers answers{.saved_found = [&](SavedScoresFound&& row) { found.push_back(row.path); }};
    CancelToken cancel;
    cancel.cancel();
    look_up_saved_scores(lookup, answers, tasks.post(), cancel);
    QCoreApplication::sendPostedEvents(qApp, QEvent::MetaCall);
    EXPECT_TRUE(found.empty());

    look_up_saved_scores(lookup, answers, tasks.post(), CancelToken{});
    QCoreApplication::sendPostedEvents(qApp, QEvent::MetaCall);
    EXPECT_EQ(found, Paths{file});
}

// Lookups started, kept instead of run, so a test gives their answers and
// ends them.
struct Started {
    LookupAnswers answers;
    std::function<void()> finished;
    CancelToken cancel;

    void deliver(const std::filesystem::path& path) const {
        answers.saved_found({path, {}, {}});
        answers.other_displays_found({path, {}, {}, {}});
    }
};

class SavedLookupsTest : public ::testing::Test {
protected:
    Started& look_up(const Paths& paths, bool streams = false) {
        lookups.look_up(request(paths, streams),
                        {.saved_found = [this](const auto& row) { found.push_back(row.path); },
                         .other_displays_found = [this](const auto& row) { displays.push_back(row.path); },
                         .stream_check_started = [this](const auto& path) { checking.push_back(path); }},
                        [this](bool current) { ends.push_back(current); });
        return started.back();
    }

    // Completing a lookup can start the next one while the callback is running.
    std::deque<Started> started;
    SavedLookups lookups{[this](SavedLookups::Request, LookupAnswers answers, std::function<void()> finished) {
        started.push_back({std::move(answers), std::move(finished), CancelToken()});
        return started.back().cancel;
    }};
    Paths found, displays, checking;
    std::vector<bool> ends;
};

TEST_F(SavedLookupsTest, AReplacedLookupsAnswersAreRefusedAndItsRowsAskedAgain) {
    auto& old = look_up({"a.mkv", "b.mkv"});
    EXPECT_TRUE(lookups.looking_up());
    EXPECT_EQ(lookups.interrupt(), (Paths{"a.mkv", "b.mkv"}));
    EXPECT_TRUE(old.cancel.cancelled());
    EXPECT_FALSE(lookups.looking_up());

    auto& current = look_up({"a.mkv"});
    current.deliver("a.mkv");
    EXPECT_EQ(found, Paths{"a.mkv"});
    EXPECT_EQ(displays, Paths{"a.mkv"});
    old.deliver("b.mkv");
    EXPECT_EQ(found, Paths{"a.mkv"});
    EXPECT_EQ(displays, Paths{"a.mkv"});
    old.finished();
    EXPECT_TRUE(lookups.looking_up());
    current.finished();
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

    auto& stream = look_up({"c.mkv"}, true);
    EXPECT_TRUE(lookups.stream_checking());
    stream.answers.stream_check_started("c.mkv");
    EXPECT_EQ(checking, Paths{"c.mkv"});
    // With nothing else under way, an interrupt still refuses its answers,
    // and asks its rows again.
    EXPECT_EQ(lookups.interrupt(), (Paths{"c.mkv"}));
    stream.answers.stream_check_started("c.mkv");
    EXPECT_EQ(checking, Paths{"c.mkv"});
    EXPECT_FALSE(lookups.stream_checking());
}

TEST_F(SavedLookupsTest, CancellingTheStreamCheckForgetsTheDueRows) {
    look_up({"a.mkv"});
    started[0].answers.stream_check_wanted("c.mkv");
    lookups.cancel_stream_check();  // a run calculates them
    EXPECT_FALSE(lookups.stream_check_due());
    EXPECT_TRUE(lookups.looking_up());  // the rows' lookup goes on
}

TEST_F(SavedLookupsTest, ARunRejectsAlreadyPostedRemuxScoresAndStatus) {
    auto& stream = look_up({"a.mkv"}, true);
    lookups.cancel_stream_check();
    EXPECT_TRUE(stream.cancel.cancelled());
    auto& current = look_up({"a.mkv"});
    stream.deliver("a.mkv");
    stream.answers.stream_check_started("a.mkv");
    stream.finished();
    stream.finished();
    EXPECT_TRUE(found.empty());
    EXPECT_TRUE(displays.empty());
    EXPECT_TRUE(checking.empty());
    EXPECT_EQ(ends, (std::vector<bool>{false}));
    current.answers.stream_check_wanted("b.mkv");
    current.finished();
    EXPECT_EQ(lookups.interrupt(), Paths{"b.mkv"});
    EXPECT_FALSE(lookups.stream_check_due());
}

TEST_F(SavedLookupsTest, CompletionBeforeLaunchReturnsCannotReplaceTheNextCancelHandle) {
    CancelToken next;
    bool first = true;
    SavedLookups pending([&](SavedLookups::Request, LookupAnswers, std::function<void()> finished) {
        if (!std::exchange(first, false)) return next;
        finished();
        return CancelToken{};
    });
    pending.look_up(request({"a.mkv"}), {}, [&](bool current) {
        EXPECT_TRUE(current);
        pending.look_up(request({"b.mkv"}), {}, [](bool) {});
    });
    EXPECT_EQ(pending.interrupt(), Paths{"b.mkv"});
    EXPECT_TRUE(next.cancelled());
}

TEST_F(SavedLookupsTest, ALookupStartedFromAnEndIsTheCurrentOne) {
    // The window's end handlers start the next lookup (a run's, the rows read
    // meanwhile): the end is taken in first.
    lookups.look_up(request({"a.mkv"}), {}, [this](bool was_current) {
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
