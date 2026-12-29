#include "cache_fixture.h"
#ifdef _WIN32
#include <windows.h>
#include <sddl.h>
#endif

namespace vml {
namespace {
using namespace cache_fixture;

void change_score_times(const fs::path& directory, std::chrono::seconds delta) {
    for (const auto& file : fs::directory_iterator(directory)) change_time(file.path(), delta);
}
// Compare filenames and metadata byte for byte, except the build stamp and black-bar rule added later.
TEST(MetricCache, StoresAResultAsThePythonApp) {
    for (const auto* name : {"stored", "stored_resolution_test"}) {
        SCOPED_TRACE(name);
        const LegacyPair pair(name);
        const auto& stored = pair.stored;
        const auto dir = pair.put(pair.cache, pair.request.recipe, pair.result, stored.at("label"));
        auto context = test::read_json(dir / "context.json");
        EXPECT_EQ(context.at("saved_by"), build_stamp());
        EXPECT_EQ(context.at("black_bars_rule"), black_bars_rule_version);
        context.erase("saved_by");
        context.erase("black_bars_rule");
        EXPECT_EQ(python_json_compact(context), stored.at("context").get<string>());
        json files = json::object();
        for (const auto& file : npz_files(dir)) {
            const auto arrays = read_npz(file).value();
            files[platform::path_text(file.filename())] = npy_text_value(arrays.at("metadata")).value();
        }
        EXPECT_EQ(files, stored.at("files"));
        const auto loaded = pair.read(pair.cache, pair.request.recipe);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->first.resample_target, pair.result.resample_target);
        expect_loaded(loaded, stored.at("result").at("metrics"), stored.at("label"));
    }
}

TEST(MetricCache, AReferenceCanBeTouchedButNotReplacedOrRemoved) {
    const Cache scores;
    const auto& folder = scores.folder;
    const auto first = scores.save("t.mp4", "here.mp4", "here");
    change_time(scores.distorted, 1h);
    const auto second = scores.save("t.mp4", "other.mp4", "other");
    EXPECT_FALSE(saved_file_at(first, false, scores.distorted));
    EXPECT_TRUE(saved_file_at(second, false, scores.distorted));
    EXPECT_TRUE(saved_file_at(first, true, folder / "here.mp4"));
    change_time(folder / "here.mp4", -1h);
    touch(folder / "other.mp4", "another file, of another size");
    EXPECT_TRUE(reference_where_saved(first));
    EXPECT_FALSE(reference_where_saved(second));
    EXPECT_FALSE(saved_file_at(second, true, folder / "other.mp4"));
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 2U);
    for (const auto& row : rows) EXPECT_EQ(row.reference_found, row.label == "here") << row.label;
    fs::remove(folder / "other.mp4");
    EXPECT_FALSE(reference_where_saved(second));
    EXPECT_FALSE(saved_file_at(second, true, folder / "other.mp4"));
}

TEST(MetricCache, CleanupBySaveDateIncludesMissingAndUnreadableComparisons) {
    Cache scores;
    const auto old = scores.save("t.mp4", "old.mp4");
    // Only the old entry needs an archive to date against the newer identity.
    scores.request.metrics.clear();
    const auto missing = scores.save("t.mp4", "gone.mp4");
    const auto fresh = scores.save("t.mp4", "new.mp4");
    const auto broken = scores.root() / "unreadable";
    fs::create_directory(broken);
    fs::remove(scores.folder / "gone.mp4");
    test::write_verified_fixture(broken / "context.json", "{");
    for (const auto& dir : {old, missing, broken}) change_score_times(dir, -40 * 24h);
    change_time(old / "identity.json", 41 * 24h);  // a later fingerprint must not change the save date
    saved_index::changed(old);
    const auto summary = cache_summary(scores.cache);
    ASSERT_EQ(summary.saved.size(), 4U);
    EXPECT_EQ(summary.saved.front().folder, fresh);
    EXPECT_GT(summary.saved.back().bytes, 0U);
    const auto now = summary.saved.front().saved;
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows.front().folder, fresh);
    auto chosen = list_saved_comparisons(scores.cache, {}, ReferenceCheck::now, UnreadableSaves::listed);
    ASSERT_EQ(chosen.size(), 4U);
    std::erase_if(chosen, [&](const auto& row) { return row.saved < now - 50 * 24h || row.saved >= now - 30 * 24h; });
    ASSERT_EQ(chosen.size(), 3U);
    for (const auto& row : chosen) EXPECT_EQ(row.reference_found, row.folder == old) << row.folder;

    // Mix in an outside folder with a real context so only its location protects it.
    SavedComparison outside;
    outside.folder = scores.folder / "elsewhere";
    fs::create_directory(outside.folder);
    fs::copy_file(fresh / "context.json", outside.folder / "context.json");
    chosen.insert(chosen.begin() + 1, outside);
    EXPECT_EQ(delete_saved_comparisons(scores.cache, chosen), (vector<bool>{true, false, true, true}));
    for (const auto& dir : {old, missing, broken}) EXPECT_FALSE(fs::exists(dir));
    EXPECT_TRUE(fs::exists(outside.folder / "context.json"));
    EXPECT_TRUE(fs::exists(fresh / "context.json"));
    const auto index = scores.index();
    ASSERT_EQ(index.size(), 1U);
    EXPECT_EQ(index.front().name, platform::path_text(fresh.filename()));
    EXPECT_EQ(scores.single().folder, fresh);
}

TEST(MetricCache, OtherDisplaysRequireCoverageEvenWhenNull) {
    Cache scores({"cvvdp"});
    auto& spec = scores.request.metrics.at(0);
    spec.coverage.reset();
    const auto files = npz_files(scores.store());
    ASSERT_EQ(files.size(), 1U);
    spec.parameters = another_display().at(0).parameters;
    const auto displays = [&] {
        return lookup_with_displays(scores.cache, scores.source, scores.distorted, scores.request).value();
    };
    ASSERT_EQ(displays().size(), 1U);
    patch_metadata(files.front(), [](json& saved) {
        auto& request = saved.at("request");
        ASSERT_TRUE(request.at("coverage").is_null());
        request.erase("coverage");
        request["unknown"] = nullptr;
    });
    EXPECT_TRUE(displays().empty());
}

TEST(MetricCache, ListsFrameAndSequenceScoresAndSkipsUnreadableChoice) {
    Cache scores({"vmaf", "cvvdp"});
    const auto saved = scores.store();
    const auto first = scores.single();
    EXPECT_EQ(first.source, scores.source);
    EXPECT_EQ(first.distorted, scores.distorted);
    EXPECT_EQ(first.keys(), (Strings{"vmaf", "cvvdp"}));
    const auto [result, label] = load_saved_comparison(first).value();
    EXPECT_EQ(label, "t.mp4");
    EXPECT_EQ(frame_of(result.metric_results, "vmaf").values, scores.frame("vmaf").values);
    const auto sequence = sequence_of(result.metric_results);
    const auto expected = sequence_of(scores.result.metric_results);
    EXPECT_EQ(sequence.score, expected.score);
    EXPECT_EQ(sequence.values, expected.values);

    const auto broken = saved / "vmaf_ffff.npz";
    test::write_verified_fixture(broken, "not a score");
    change_time(broken, 5min);
    saved_index::changed(saved);
    const auto newest = scores.single();
    const auto files = score_files_in_load_order(newest, "vmaf", {});
    ASSERT_EQ(files.size(), 2U);
    EXPECT_EQ(files[0]->file, broken);
    EXPECT_FALSE(read_saved_score(broken));
    const auto chosen = load_saved_comparison(newest, {{"vmaf", broken}}).value();
    EXPECT_EQ(frame_of(chosen.first.metric_results, "vmaf").values, scores.frame("vmaf").values);
}

TEST(MetricCache, DeletingAComparisonNeverFollowsLinksOrPartlyDeletesHeldScores) {
    Cache scores({"vmaf", "cvvdp"});
    const auto dir = scores.store();
    const auto row = scores.single();
    const auto remove = [&](const SavedComparison& item) {
        return delete_saved_comparisons(scores.cache, {item});
    };
    auto outside = row;
    outside.folder = scores.source;
    EXPECT_EQ(remove(outside), vector<bool>{false});
    EXPECT_TRUE(fs::exists(scores.source));

    const auto aside = scores.root() / ".deleted";
    const auto keep = scores.folder.write("pointed/keep.txt", "keep");
    fs::remove_all(aside);
    std::error_code error;  // Windows may not allow symlinks
    fs::create_directory_symlink(keep.parent_path(), aside, error);
    if (!error) {
        EXPECT_EQ(remove(row), vector<bool>{false});
        EXPECT_TRUE(fs::exists(keep));
        EXPECT_TRUE(fs::exists(dir / "context.json"));
        fs::remove(aside);
    }
#ifdef _WIN32
    {
        const HeldFile held(row.scores.at(0).file, _SH_DENYNO);
        ASSERT_TRUE(held.open());
        EXPECT_EQ(remove(row), vector<bool>{false});
        EXPECT_TRUE(fs::exists(dir / "context.json"));
        EXPECT_EQ(scores.single().scores.size(), 2U);
    }
    // A previous failed deletion under the same name must not block the new one.
    const auto leftover = aside / dir.filename();
    fs::create_directories(leftover);
    touch(leftover / "vmaf_0.npz", "held");
    const HeldFile still_open(leftover / "vmaf_0.npz", _SH_DENYNO);
    ASSERT_TRUE(still_open.open());
#endif
    EXPECT_EQ(remove(row), vector<bool>{true});
    EXPECT_FALSE(fs::exists(dir));
    EXPECT_TRUE(scores.list().empty());
}

TEST(MetricCache, CancelledCountAndListingCanRetry) {
    const Cache scores;
    scores.save("a.mp4");
    scores.save("b.mp4");
    const auto stopped = cache_summary(scores.cache, [] { return true; });
    EXPECT_EQ(stopped.saved.size(), 0);
    EXPECT_TRUE(stopped.saved.empty());
    int asked = 0;
    const auto cancel = [&] { return ++asked > 1; };
    EXPECT_TRUE(list_saved_comparisons(scores.cache, cancel).empty());
    EXPECT_EQ(scores.list().size(), 2U);
    EXPECT_EQ(cache_summary(scores.cache).saved.size(), 2);
    asked = 0;
    EXPECT_EQ(list_saved_comparisons(scores.cache, cancel, ReferenceCheck::later).size(), 2U);
    EXPECT_EQ(asked, 0);
}

TEST(MetricCache, DeferredReferenceChecksCanBeCancelled) {
    Cache scores;
    scores.seed();
    scores.save("c.mp4", "r.mp4");
    fs::remove(scores.source);
    for (bool defer : {true, false}) {
        SCOPED_TRACE(defer);
        const auto when = defer ? ReferenceCheck::later : ReferenceCheck::now;
        const auto rows = list_saved_comparisons(scores.cache, {}, when);
        ASSERT_EQ(rows.size(), 3U);
        vector<bool> expected;
        for (const auto& row : rows) {
            expected.push_back(row.source.filename() == "r.mp4");
            EXPECT_EQ(row.reference_checked, !defer);
            EXPECT_EQ(row.reference_found, defer || expected.back());
        }
        if (!defer) fs::remove(scores.folder / "r.mp4");  // already checked
        EXPECT_EQ(references_found(rows), expected);
        if (defer) {
            EXPECT_TRUE(references_found(rows, [] { return true; }).empty());
        }
    }
}

TEST(MetricCache, ListingTracksNotifiedAndExternalChanges) {
    const Cache scores;
    const auto first = scores.save("a.mp4");
    ASSERT_EQ(scores.single().folder, first);
    const auto second = scores.save("b.mp4");
    ASSERT_EQ(scores.list().size(), 2U);
    const auto copied = scores.root() / "copied";
    fs::copy(second, copied);
    fs::remove_all(first);
    std::set<fs::path> folders;
    const auto rows = scores.list();
    ASSERT_EQ(rows.size(), 2U);
    for (const auto& row : rows) {
        EXPECT_EQ(row.label, "b.mp4");
        folders.insert(row.folder);
    }
    EXPECT_EQ(folders, (std::set<fs::path>{second, copied}));
}

// #286. Change the scores between reading two folders to catch a stale overwrite.
enum class DuringScan { clear, rebuild, erase };

void change_during_reading(DuringScan action) {
    const bool erase = action == DuringScan::erase;
    const Cache scores(erase ? Strings{"vmaf"} : Strings{"vmaf", "psnr"});
    const auto& cache = scores.cache;
    const auto a = scores.save("a.mp4");
    const auto b = scores.save("b.mp4");
    const auto [earlier, later] = std::minmax(a, b);
    // A save only updates an existing index. Start cold except for the rebuild.
    if (action == DuringScan::rebuild) {
        ASSERT_EQ(scores.index().size(), 2U);
    }
    int calls = 0;
    const auto between_folders = [&] {
        if (++calls != 2) return false;
        if (erase) {
            SavedComparison first;
            first.folder = earlier;  // index scans folders in name order
            EXPECT_EQ(delete_saved_comparisons(cache, {first}), vector<bool>{true});
        } else {
            // On the first scan leave the unread folder intact as a control.
            // During rebuild also exercise a change ahead of the cursor.
            const auto clear = [&](const char* name) {
                clear_metrics(cache, scores.source, scores.folder / name, scores.request.recipe, {scores.spec("psnr")});
            };
            clear(earlier == a ? "a.mp4" : "b.mp4");
            if (action == DuringScan::rebuild) clear(later == a ? "a.mp4" : "b.mp4");
        }
        return false;
    };
    if (action == DuringScan::rebuild) {
        ASSERT_TRUE(saved_index::rebuild(cache, between_folders));
    } else {
        const auto after = saved_index::comparisons(cache, between_folders);
        ASSERT_TRUE(after);
        if (erase) {
            // #287. Check this listing. A second listing would remove a ghost anyway.
            ASSERT_EQ(after->size(), 1U);
            EXPECT_EQ(after->front().name, platform::path_text(later.filename()));
            return;
        }
        ASSERT_EQ(after->size(), 2U);
        for (const auto& row : *after) {
            const bool first = row.name == platform::path_text(earlier.filename());
            EXPECT_EQ(row.scores.size(), first ? 1U : 2U) << row.name;
        }
    }
    const auto listed = scores.list();
    ASSERT_EQ(listed.size(), 2U);
    EXPECT_NE(listed[0].folder, listed[1].folder);
    for (const auto& row : listed) {
        EXPECT_TRUE(row.folder == earlier || row.folder == later);
        const auto keys = row.keys();
        const bool unchanged = action == DuringScan::clear && row.folder == later;
        EXPECT_EQ(keys.size(), unchanged ? 2U : 1U);
        EXPECT_TRUE(std::ranges::find(keys, "vmaf") != keys.end());
        EXPECT_EQ(std::ranges::find(keys, "psnr") != keys.end(), unchanged);
    }
}

TEST(MetricCache, ClearingDuringFirstListing) { change_during_reading(DuringScan::clear); }
TEST(MetricCache, ClearingDuringRebuild) { change_during_reading(DuringScan::rebuild); }
TEST(MetricCache, DeletingDuringFirstListing) { change_during_reading(DuringScan::erase); }

TEST(MetricCache, InterruptedSaveKeepsItsMarkUntilCompleted) {
    Cache scores;
    const auto saved = scores.save("a.mp4");
    const auto initial = scores.single();
    ASSERT_EQ(initial.scores.size(), 1U);
    saved_index::changing(saved);
    for (const auto* name : {"vmaf_0001.npz", "vmaf_0002.npz"}) {
        fs::copy_file(initial.scores.at(0).file, saved / name);
        EXPECT_EQ(scores.single().scores.size(), npz_files(saved).size());
    }
}

TEST(MetricCache, ManualScoreDeletionRequiresAnIndexRebuild) {
    Cache scores({"vmaf", "psnr"});
    const auto saved = scores.save("a.mp4");
    const auto original = scores.single();
    ASSERT_EQ(original.scores.size(), 2U);
    fs::remove(original.scores.at(0).file);
    EXPECT_EQ(scores.single().keys(), original.keys());
    EXPECT_EQ(saved_index::rebuild(scores.cache), 1);
    EXPECT_EQ(scores.single().keys(), Strings{original.scores.at(1).key});
    // Clear also sweeps partial saves and a blocked staging path.
    const auto stray = scores.root() / "partial";
    fs::create_directory(stray);
    touch(stray / "psnr_1.npz", "orphan");
    touch(scores.root() / ".deleted", "not a directory");
    const auto cleared = clear_saved_results(scores.cache);
    EXPECT_EQ(cleared.removed, 1);
    EXPECT_TRUE(cleared.failed.empty());
    EXPECT_FALSE(fs::exists(stray));
    EXPECT_TRUE(scores.list().empty());
    EXPECT_EQ(cache_summary(scores.cache).saved.size(), 0);
    EXPECT_FALSE(fs::exists(saved));
}

// Use one rollback journal even when two paths point to the same cache.
TEST(MetricCache, ReopenLegacyWalJournal) {
    const Cache scores;
    scores.save("a.mp4");
    ASSERT_EQ(scores.list().size(), 1U);
    const auto journal = [&scores] {
        std::ifstream file(scores.index_path(), std::ios::binary);
        char header[20] = {};
        file.read(header, sizeof header);
        return std::pair<int, int>(header[18], header[19]);
    };
    EXPECT_EQ(journal(), std::pair(1, 1));
    EXPECT_FALSE(fs::exists(scores.index_path().string() + "-wal"));

    {  // As an earlier build left it.
        std::fstream file(scores.index_path(), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(18);
        file.write("\x02\x02", 2);
        file.close();
        ASSERT_TRUE(file);
    }
    ASSERT_EQ(journal(), std::pair(2, 2));
    EXPECT_EQ(scores.list().size(), 1U);
    EXPECT_EQ(journal(), std::pair(1, 1));
}

#ifdef _WIN32
// A denied directory listing must not turn into an empty index or delete the bitrate store.
TEST(MetricCache, AListingThatCannotOpenTheFolderKeepsTheIndex) {
    const Cache scores;
    const auto& cache = scores.cache;
    scores.seed();
    const auto v2 = scores.root();
    const auto set_access = [&v2](const wchar_t* sddl) {
        PSECURITY_DESCRIPTOR descriptor = nullptr;
        const bool set = ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &descriptor,
                                                                              nullptr) &&
                         SetFileSecurityW(v2.c_str(), DACL_SECURITY_INFORMATION, descriptor);
        LocalFree(descriptor);
        return set;
    };
    // Its contents may not be listed (FILE_LIST_DIRECTORY denied to everyone).
    ASSERT_TRUE(set_access(L"D:P(D;;0x1;;;WD)(A;OICI;FA;;;WD)"));
    std::error_code unlisted;
    fs::directory_iterator{v2, unlisted};
    const auto while_denied = saved_index::comparisons(cache);
    // Settings' Delete of them all: none could be listed, so none's bitrate goes.
    fs::create_directories(bitrate_store_folder(cache));
    clear_saved_results(cache);
    ASSERT_TRUE(set_access(L"D:P(A;OICI;FA;;;WD)"));
    EXPECT_TRUE(fs::exists(bitrate_store_folder(cache)));
    EXPECT_TRUE(unlisted);
    ASSERT_TRUE(while_denied.has_value());
    EXPECT_EQ(while_denied->size(), 2U);
    EXPECT_EQ(scores.list().size(), 2U);
}
#endif

// Corrupt an interior page after the schema or the header itself.
void check_index_damage(std::streamoff offset) {
    const Cache scores;
    scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto path = scores.index_path();
    // Each access repairs the index, so damage it afresh before each check.
    const auto damage = [&] {
        auto bytes = platform::read_file(path);
        ASSERT_TRUE(bytes);
        const auto start = static_cast<std::size_t>(offset);
        ASSERT_GT(bytes->size(), start);
        bytes->replace(start, string::npos, bytes->size() - start, 'x');
        test::write_verified_fixture(path, *bytes);
    };
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(scores.index().size(), 1U);
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(cache_summary(scores.cache).saved.size(), 1);
    ASSERT_NO_FATAL_FAILURE(damage());
    EXPECT_EQ(saved_index::rebuild(scores.cache), 1);
    EXPECT_EQ(scores.index().size(), 1U);
}

TEST(MetricCache, RecoverDamagedIndexPage) { check_index_damage(4096); }
TEST(MetricCache, RecoverDamagedIndexHeader) { check_index_damage(0); }

#ifdef _WIN32
TEST(MetricCache, RebuildRetriesLockedFiles) {
    Cache scores;
    const auto healthy = scores.save("test.mp4", "good.mp4", "healthy");
    // The locked folders need only their real context and identity files.
    scores.request.metrics.clear();
    const auto context = scores.save("test.mp4", "a.mp4", "context");
    const auto identity = scores.save("test.mp4", "b.mp4", "identity");
    ASSERT_EQ(scores.index().size(), 3U);
    {
        const HeldFile held_context(context / "context.json");
        const HeldFile held_identity(identity / "identity.json");
        ASSERT_TRUE(held_context.open());
        ASSERT_TRUE(held_identity.open());
        EXPECT_EQ(saved_index::rebuild(scores.cache), 1);
        // Read the surviving row without triggering another scan.
        const string name = platform::path_text(healthy.filename());
        const auto kept = saved_index::records(scores.cache, {name}, {});
        ASSERT_TRUE(kept);
        ASSERT_EQ(kept->size(), 1U);
        EXPECT_EQ(kept->front().name, name);
    }
    const auto recovered = scores.index();
    EXPECT_EQ(recovered.size(), 3U);
    const auto check = [&](const fs::path& folder, const string& label, const string& reference) {
        SCOPED_TRACE(label);
        const auto row = std::ranges::find(recovered, platform::path_text(folder.filename()), &IndexedComparison::name);
        ASSERT_NE(row, recovered.end());
        EXPECT_EQ(row->label, label);
        EXPECT_EQ(row->source_identity, file_identity(scores.folder / reference));
    };
    check(healthy, "healthy", "good.mp4");
    check(context, "context", "a.mp4");
    check(identity, "identity", "b.mp4");
}

TEST(MetricCache, ChangeRetriesLockedContext) {
    const Cache scores({"vmaf", "psnr"});
    const auto saved = scores.store();
    ASSERT_EQ(scores.single().scores.size(), 2U);
    HeldFile held(saved / "context.json");
    ASSERT_TRUE(held.open());
    {
        const saved_index::Change change(saved);
        fs::remove(metric_path(saved, scores.spec("psnr")));
    }
    EXPECT_EQ(scores.list().size(), 1U);
    held.release();
    EXPECT_EQ(scores.single().keys(), Strings{"vmaf"});
}
#endif

void check_stale_listing(bool locked) {
    SCOPED_TRACE(locked ? "locked" : "stale reading markers");
    const Cache scores(Strings{});
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
    test::edit_json(saved / "identity.json",  // a change the index was not told of
                    [](json& identity) { identity["source"]["path"] = "Y:/elsewhere/s.mp4"; });
#ifdef _WIN32
    if (locked) {
        touch(cache / "saved_results.stale", "");
        const HeldFile held(saved / "context.json");
        ASSERT_TRUE(held.open());
        EXPECT_TRUE(saved_index::comparisons(cache));
    } else
#endif
    {
        touch(cache / "saved_results.stale.reading.1-2", "");
        touch(cache / "saved_results.stale.reading", "");
    }
    const auto listed = scores.index();
    ASSERT_EQ(listed.size(), 1U);
    EXPECT_EQ(listed.at(0).source_identity, "Y:/elsewhere/s.mp4");
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale.reading.1-2"));
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale.reading"));
}

TEST(MetricCache, CancelledScanRetainsStaleMarker) {
    const Cache scores;
    const auto& cache = scores.cache;
    scores.save("a.mp4");
    ASSERT_EQ(scores.list().size(), 1U);
    touch(cache / "saved_results.stale", "");
    EXPECT_FALSE(saved_index::comparisons(cache, [] { return true; }));
    Paths pending;
    for (const auto& entry : fs::directory_iterator(cache)) {
        if (entry.path().filename().string().starts_with("saved_results.stale.reading.")) {
            pending.push_back(entry.path());
        }
    }
    ASSERT_EQ(pending.size(), 1U);
    EXPECT_EQ(scores.index().size(), 1U);
    EXPECT_FALSE(fs::exists(pending.front()));
}

TEST(MetricCache, RecoverInterruptedStaleScan) { check_stale_listing(false); }
#ifdef _WIN32
TEST(MetricCache, RecoverLockedStaleScan) { check_stale_listing(true); }
// Changes blocked by a read-only index must be visible immediately and after recovery.
TEST(MetricCache, AChangeTheIndexCannotTakeIsReadLater) {
    const Cache scores({"vmaf", "psnr"});
    const auto& cache = scores.cache;
    scores.store();
    ASSERT_EQ(scores.index().size(), 1U);
    const auto index = scores.index_path();

    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_READONLY));
    clear_metrics(cache, scores.source, scores.distorted, scores.request.recipe, {scores.spec("psnr")});
    const auto held = scores.list();
    ASSERT_TRUE(SetFileAttributesW(index.c_str(), FILE_ATTRIBUTE_NORMAL));
    ASSERT_EQ(held.size(), 1U);
    EXPECT_EQ(held.at(0).keys(), Strings{"vmaf"});
    EXPECT_EQ(scores.single().keys(), Strings{"vmaf"});
    EXPECT_FALSE(fs::exists(cache / "saved_results.stale"));
}

// A failed move to .deleted must keep the entire folder and its saved bitrate.
TEST(MetricCache, ADeleteAllLeavesOneInUseWholeAndSaysSo) {
    const Cache scores;
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto [a, b] = scores.seed();
    const auto hash_a = save_test_bitrate(scores, a, folder / "a.mp4");
    const auto hash_b = save_test_bitrate(scores, b, folder / "b.mp4");
    ASSERT_TRUE(saved_bitrate_of_file(cache, hash_b, folder / "b.mp4"));
    fs::path last;  // the last of a's files by name, after its context.json
    std::ptrdiff_t files = 0;
    for (const auto& file : fs::directory_iterator(a)) {
        last = (std::max)(last, file.path());
        ++files;
    }
    HeldFile held(last);
    ASSERT_TRUE(held.open());
    const auto cleared = clear_saved_results(cache);
    held.release();
    EXPECT_EQ(cleared.removed, 1);
    EXPECT_EQ(cleared.failed, Paths{a});
    EXPECT_FALSE(fs::exists(b));
    EXPECT_EQ(std::distance(fs::directory_iterator(a), {}), files);
    EXPECT_TRUE(saved_bitrate_of_file(cache, hash_a, folder / "a.mp4"));
    EXPECT_FALSE(saved_bitrate_of_file(cache, hash_b, folder / "b.mp4"));
    const auto listed = scores.single();
    EXPECT_EQ(listed.folder, a);

    SavedComparison gone;
    gone.folder = b;
    const ClearedResults again = delete_and_count(cache, {listed, gone});
    EXPECT_EQ(again.removed, 1);
    EXPECT_TRUE(again.failed.empty());
    // On a drive that went away, nothing is known to be gone.
    const auto unplugged = folder / "unplugged";
    gone.folder = unplugged / "v2" / b.filename();
    EXPECT_EQ(delete_and_count(unplugged, {gone}).failed, Paths{gone.folder});
}

// Without the surviving comparison's identity, no bitrate can safely be discarded.
TEST(MetricCache, DeleteAllKeepsBitrateWhenIdentityIsLocked) {
    const Cache scores;
    const auto saved = scores.store();
    const auto hash = save_test_bitrate(scores, saved, scores.distorted);
    {
        const HeldFile identity(saved / "identity.json");
        ASSERT_TRUE(identity.open());
        EXPECT_EQ(clear_saved_results(scores.cache).failed, Paths{saved});
    }
    EXPECT_TRUE(saved_bitrate_of_file(scores.cache, hash, scores.distorted));
}

// An unavailable junction target is temporary. The index must survive without a rescan.
TEST(MetricCache, AJunctionAwayForOneListingKeepsTheIndex) {
    const Cache scores(Strings{});
    const auto& folder = scores.folder;
    const auto& cache = scores.cache;
    const auto saved = scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto target = folder / "elsewhere";
    fs::rename(cache / "v2", target);
    const string link = "mklink /J \"" + (cache / "v2").string() + "\" \"" + target.string() + "\" >nul";
    ASSERT_EQ(std::system(link.c_str()), 0);
    ASSERT_EQ(scores.list().size(), 1U);
    fs::rename(target, folder / "away");
    EXPECT_TRUE(scores.list().empty());  // nothing there to open meanwhile
    fs::rename(folder / "away", target);
    int read = 0;
    const auto listed = saved_index::comparisons(cache, [&] {
        ++read;
        return false;
    });
    fs::remove(cache / "v2");  // the link only
    ASSERT_TRUE(listed);
    ASSERT_EQ(listed->size(), 1U);
    EXPECT_EQ(listed->front().name, platform::path_text(saved.filename()));
    EXPECT_EQ(read, 0) << "folders read again: the index was emptied";
}
#endif

}  // namespace
}  // namespace vml
