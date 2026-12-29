#include "cache_fixture.h"
#include "vml/saved_relocation.h"

namespace vml {
namespace {
using namespace cache_fixture;

TEST(MetricCache, ARelocatedPathTakesTheNewFolderForTheOld) {
    const auto moved = [](const char* path, const char* from, const char* to) {
        const auto found = relocated_path(path, from, to);
        return found ? platform::path_text(*found) : string("-");
    };
#ifdef _WIN32
    EXPECT_EQ(moved(R"(Y:\Media\a\b.mkv)", R"(Y:\Media)", R"(\\192.0.2.10\share\Movies)"),
              R"(\\192.0.2.10\share\Movies\a\b.mkv)");
    EXPECT_EQ(moved(R"(\\Server\Share\Movies\b.mkv)", R"(\\server\share\movies\)", R"(\\10.0.0.2\share\Movies)"),
              R"(\\10.0.0.2\share\Movies\b.mkv)");
    EXPECT_EQ(moved("Y:/Media/b.mkv", R"(Y:\Media)", R"(E:\)"), R"(E:\b.mkv)");
    EXPECT_EQ(moved(R"(D:\b.mkv)", R"(D:\)", R"(E:\Films)"), R"(E:\Films\b.mkv)");
    EXPECT_EQ(moved(R"(Y:\Media2\b.mkv)", R"(Y:\Media)", R"(E:\)"), "-");  // not a whole name
    EXPECT_EQ(moved(R"(C:\Movies\b.mkv)", R"(Y:\Media)", R"(E:\)"), "-");
    EXPECT_EQ(moved(R"(Y:\Media\b.mkv)", R"(Y:\Media)", ""), "-");  // no new folder (the command line's "")
#else
    EXPECT_EQ(moved("/Volumes/Old/Movies/b.mkv", "/Volumes/Old", "/Volumes/New"), "/Volumes/New/Movies/b.mkv");
    EXPECT_EQ(moved("/Volumes/Old2/b.mkv", "/Volumes/Old", "/Volumes/New"), "-");
    EXPECT_EQ(moved("/Volumes/old/b.mkv", "/Volumes/Old", "/Volumes/New"), "-");  // case tells names apart
#endif
}

struct Move : Cache {
    using Cache::Cache;
    fs::path from = folder / "old", to = folder / "new";

    void copy(const string& name) const {
        fs::create_directories(to);
        copy_keeping_time(from / name, to / name);
    }
    auto plan() const { return plan_relocation(list(), from, to); }
    auto relative_plan(const vector<SavedComparison>& rows) const {
        struct RestoreDirectory {
            fs::path previous = fs::current_path();
            ~RestoreDirectory() {
                std::error_code error;
                fs::current_path(previous, error);
                EXPECT_FALSE(error) << error.message();
            }
        } restore;
        fs::current_path(folder.path());
        return plan_relocation(rows, "old", "new");
    }
};

// Relative paths must be fixed at preview, even if the working directory changes before applying.
TEST(MetricCache, RelocationChecksEachPairBeforeAndAfterPreview) {
    Move move({"vmaf", "cvvdp"});
    const auto good = move.save("old/valid.mp4", "old/r.mp4");
    // Only the verified pair needs score archives. The others exercise file identity checks.
    const auto both = std::exchange(move.request.metrics, Specs{});
    const auto bad = move.save("old/wrong.mp4", "old/r.mp4");
    const auto changed = move.save("old/changed.mp4", "old/r.mp4");
    move.request.metrics = both;
    move.copy("valid.mp4");
    move.copy("changed.mp4");
    fs::rename(move.from / "r.mp4", move.to / "r.mp4");
    touch(move.to / "wrong.mp4", "another encode");
    const auto rows = move.list();
    const auto plan = move.relative_plan(rows);
    ASSERT_EQ(rows.size(), 3U);
    ASSERT_EQ(plan.size(), rows.size());
    const auto context = test::read_json(changed / "context.json");
    const auto identity = identity_of(changed);
    touch(move.to / "changed.mp4", "changed after preview");
    const auto done = relocate_saved(plan);
    ASSERT_EQ(done.size(), plan.size());
    const std::map<fs::path, RelocationResult> expected{{good, RelocationResult::rewritten},
                                                       {bad, RelocationResult::not_verified},
                                                       {changed, RelocationResult::changed_since}};
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        SCOPED_TRACE(item.label);
        EXPECT_TRUE(item.test.to.is_absolute());
        EXPECT_EQ(item.reference.check, RelocationCheck::same_file);
        EXPECT_EQ(item.test.check, item.folder == bad ? RelocationCheck::different_file : RelocationCheck::same_file);
        EXPECT_EQ(item.verified(), item.folder != bad);
        EXPECT_EQ(done[i], expected.at(item.folder));
    }
    EXPECT_EQ(test::read_json(changed / "context.json"), context);
    EXPECT_EQ(identity_of(changed), identity);
    const auto after = move.list();
    ASSERT_EQ(after.size(), rows.size());
    for (const auto& row : after) {
        const auto was = std::ranges::find(rows, row.folder, &SavedComparison::folder);
        ASSERT_NE(was, rows.end());
        EXPECT_EQ(row.label, was->label);
        using std::chrono::microseconds;
        EXPECT_EQ(std::chrono::floor<microseconds>(row.saved), std::chrono::floor<microseconds>(was->saved));
        const auto& parent = row.folder == good ? move.to : move.from;
        EXPECT_EQ(identity_path(row.source), identity_path(parent / "r.mp4"));
        EXPECT_EQ(identity_path(row.distorted), identity_path(parent / was->distorted.filename()));
        EXPECT_EQ(row.reference_found, row.folder == good);
    }
    const auto loaded = move.load("new/valid.mp4", "new/r.mp4");
    ASSERT_TRUE(loaded);
    EXPECT_EQ(frame_of(loaded->first.metric_results, "vmaf").values, move.frame("vmaf").values);
    EXPECT_EQ(sequence_of(loaded->first.metric_results).score, sequence_of(move.result.metric_results).score);
}

TEST(MetricCache, RelocationRequiresAnUnchangedFileOrMatchingStream) {
    Move move;
    const auto time = fine_time(move.folder.write("old/a.mp4", "the test video"));
    move.save("old/a.mp4", "old/r.mp4");
    const auto rows = move.list();
    const auto preview = [&] { return plan_relocation(rows, move.from, move.to); };
    const auto absent = preview();
    ASSERT_EQ(absent.size(), 1U);
    EXPECT_EQ(absent.front().test.check, RelocationCheck::not_found);
    CancelToken stop;
    EXPECT_TRUE(plan_relocation(rows, move.from, move.to, [&](int, int) { stop.cancel(); }, stop).empty());
    EXPECT_TRUE(stop.cancelled());
    EXPECT_TRUE(plan_relocation(rows, move.from, move.to, {}, stop).empty());
    move.copy("r.mp4");
    move.copy("a.mp4");
    const auto check = [&](fs::file_time_type stamp, RelocationCheck expected) {
        SCOPED_TRACE(testing::PrintToString(expected));
        fs::last_write_time(move.to / "a.mp4", stamp);
        const auto plan = preview();
        ASSERT_EQ(plan.size(), 1U);
        EXPECT_EQ(plan.front().reference.check, RelocationCheck::same_file);
        EXPECT_EQ(plan.front().test.check, expected);
        EXPECT_EQ(plan.front().verified(), expected == RelocationCheck::same_file);
        if (expected == RelocationCheck::written_since) {
            EXPECT_EQ(relocate_saved(plan), vector<RelocationResult>{RelocationResult::not_verified});
        }
    };
    check(on_fat(time), RelocationCheck::same_file);
    check(time + 1h, RelocationCheck::written_since);

    bool edited = false;
    const test::FingerprintersOff reset;
    set_stream_fingerprinter([&](const fs::path& file, int packets, const CancelToken& cancel) -> optional<string> {
        if (edited && file.filename() == "a.mp4" && !packets) return "changed outside samples";
        return read_fixture_stream(file, packets, cancel);
    });
    ASSERT_TRUE(record_streams(move.cache, move.from / "a.mp4"));
    edited = true;
    check(time + 1h, RelocationCheck::different_file);
    edited = false;
    check(time + 2h, RelocationCheck::same_file);
}

TEST(MetricCache, SyntheticRelocationFollowsReferenceAndRefusesAnIndependentMove) {
    Move move;
    ResampleTarget target{1280, "720p"};
    target.scaler = "lanczos";
    move.request.recipe.resample_test = target;
    auto& result = move.result;
    result.source = move.folder.write("old/r.mp4", "the reference");
    result.distorted = synthetic_resample_distorted_path(result.source, target);
    result.distorted_info.path = result.source;
    result.resample_target = target;
    result.scale_algorithm = target.scaler;
    const auto saved = store_result(move.cache, result.source, result.source, move.request.recipe, result,
                                    "r [720p]", move.request.metrics);
    move.copy("r.mp4");
    fs::remove_all(move.from);
    const auto path = move.to / "r.mp4";
    const auto synthetic = synthetic_resample_distorted_path(path, target);
    const auto plan = move.plan();
    ASSERT_EQ(plan.size(), 1U);
    EXPECT_EQ(plan.front().reference.check, RelocationCheck::same_file);
    EXPECT_TRUE(plan.front().test.moves);
    EXPECT_EQ(plan.front().test.check, RelocationCheck::follows_reference);
    EXPECT_EQ(plan.front().test.to, synthetic);
    ASSERT_TRUE(plan.front().verified());

    const auto context = test::read_json(saved / "context.json");
    const auto identity = identity_of(saved);
    {
        cache_parts::FolderEdit edit(saved);
        EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, saved, nullopt, synthetic), std::runtime_error);
    }
    EXPECT_EQ(test::read_json(saved / "context.json"), context);
    EXPECT_EQ(identity_of(saved), identity);

    EXPECT_EQ(relocate_saved(plan), vector<RelocationResult>{RelocationResult::rewritten});
    const auto after = move.single();
    EXPECT_EQ(after.source, path);
    EXPECT_EQ(after.distorted, synthetic);
    EXPECT_TRUE(after.reference_found);
    const auto moved = identity_of(after.folder);
    EXPECT_EQ(moved["distorted"]["path"], file_identity(path));
    EXPECT_EQ(moved["distorted"]["path"], moved["source"]["path"]);
    const auto info = test::read_json(after.folder / "context.json").at("distorted_info");
    EXPECT_EQ(platform::path_from_text(info.at("path").get<string>()), path);
    EXPECT_TRUE(move.load("new/r.mp4", "new/r.mp4"));
}

}  // namespace
}  // namespace vml
