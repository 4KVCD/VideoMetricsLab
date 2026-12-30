#include <atomic>
#include <future>
#include <latch>
#include <mutex>

#include "cache_fixture.h"
#include "sqlite3.h"

namespace vml {
namespace {
using namespace cache_fixture;

// A sampled digest is independent of the path. Fingerprint times snap to frames.
TEST(MetricCache, FilesAreKnownByTheirContent) {
    const test::Folder folder;
    // One known v1 digest covers both edges, the middle and a deliberately
    // unsampled gap. It was calculated independently with Python's hashlib.
    string bytes(3 << 20, 'x');
    bytes.front() = 'a';
    bytes.back() = 'b';
    bytes[bytes.size() / 2] = 'c';
    bytes[1 << 20] = 'd';
    EXPECT_EQ(sampled_file_hash(folder.write("large.mkv", bytes)),
              "10aca5d154bbc77e3ad68c815acb7ff26d51d82f0d447e41e68ec0d9c5d8883b");
    const auto original = sampled_file_hash(folder.write("a.mkv", "small"));
    ASSERT_TRUE(original);
    EXPECT_EQ(sampled_file_hash(folder.write("copy.mkv", "small")), original);
    const auto edited = sampled_file_hash(folder.write("edited.mkv", "Small"));
    ASSERT_TRUE(edited);
    EXPECT_NE(edited, original);
    EXPECT_FALSE(sampled_file_hash(folder / "missing.mkv"));

    // 8 s at 24 fps: frames 32, 64, 96, 128 and 160, each at its middle; an
    // MP4's 7.999 s and 24.003 fps (its rounded duration's) give the same.
    const auto times = fingerprint_times(8.0, 24.0);
    ASSERT_EQ(times.size(), 5U);
    EXPECT_DOUBLE_EQ(times[0], 32.5 / 24.0);
    EXPECT_DOUBLE_EQ(times[4], 160.5 / 24.0);
    EXPECT_EQ(fingerprint_times(7.999, 24.003), times);
    EXPECT_TRUE(fingerprint_times(8.0, 0.0).empty());
}


// Read a test against its original reference unless a particular copy or remux is under test.
struct StreamPair : Cache {
    using Cache::Cache;
    fs::path put_pair() const { return save("t.mkv", "s.mkv"); }

    // These candidates participate in folder selection, but no score is read from them.
    fs::path save_for_lookup(const string& test, const string& ref) {
        auto requested = std::exchange(request.metrics, {});
        const auto path = save(test, ref);
        request.metrics = std::move(requested);
        EXPECT_TRUE(fs::is_regular_file(path / "context.json")) << path;
        EXPECT_TRUE(fs::is_regular_file(path / "identity.json")) << path;
        return path;
    }

    // A missing score archive or a deleted folder can mask an incorrect match.
    void expect_fresh(const fs::path& base, const string& test, const string& ref, bool whole) const {
        const auto ref_path = folder / ref;
        const auto test_path = folder / test;
        ASSERT_TRUE(fs::is_regular_file(ref_path)) << ref_path;
        ASSERT_TRUE(fs::is_regular_file(test_path)) << test_path;
        StreamReads reads{.whole = whole};
        const auto path = recipe_directory(base, ref_path, test_path, request.recipe, &reads);
        EXPECT_EQ(path, base / "v2" / recipe_hash(ref_path, test_path, request.recipe));
        EXPECT_FALSE(fs::exists(path)) << path;
    }

    bool record(const string& test = "t.mkv") const { return record_streams(cache, folder / test); }
    bool wanted(const string& test = "t.mkv") const { return streams_wanted(cache, folder / test); }
    void confirm(const string& test, const string& ref = "s.mkv") const {
        record_saved_files(cache, folder / ref, folder / test, request.recipe);
    }
    void copy(const string& from, const string& to, std::chrono::seconds later = 0s) const {
        copy_keeping_time(folder / from, folder / to);
        if (later != 0s) change_time(folder / to, later);
    }
    auto with_stream(const string& test, const string& ref = "s.mkv") const {
        StreamReads whole{.whole = true};
        return load(test, ref, &whole);
    }
};

enum class Remux { hit, miss, deferred, cancelled };

struct Streams : StreamPair {
    explicit Streams(const Strings& keys = {"vmaf"}) : StreamPair(keys) {
        folder.write("s.mkv", "R/ref|mkv");
        folder.write("t.mkv", "A/a|mkv");
        enable_stream_reads();
    }

    void enable_stream_reads() {
        set_stream_fingerprinter([this](const fs::path& file, int packets, const CancelToken& cancel) {
            reads.push_back((packets ? "prefix " : "whole ") + platform::path_text(file.filename()));
            return read_fixture_stream(file, packets, cancel);
        });
    }

    // Two references can show the same sampled pictures and differ later in the stream.
    void sample_pictures() {
        set_video_fingerprinter([this](const fs::path& file, const CancelToken& cancel) {
            reads.push_back("pictures " + platform::path_text(file.filename()));
            return read_fixture_stream(file, 1, cancel);
        });
    }

    // A miss alone doesn't tell us whether we rejected a file before reading its whole stream.
    auto expect(const string& test, const string& ref, Remux answer, const Strings& work = {}) {
        SCOPED_TRACE(ref + " / " + test + " expecting " + testing::PrintToString(work));
        reads.clear();
        announced.clear();
        StreamReads access{.whole = answer != Remux::deferred};
        access.announce = [&](const auto& file) { announced.push_back(file); };
        if (answer == Remux::cancelled) access.cancel.cancel();
        auto found = load(test, ref, &access);
        EXPECT_EQ(found.has_value(), answer == Remux::hit);
        EXPECT_EQ(access.whole_wanted, answer == Remux::deferred);
        EXPECT_EQ(reads, work);
        if (answer == Remux::cancelled) {
            EXPECT_TRUE(announced.empty());
        }
        if (found) {
            EXPECT_EQ(found->first.source, folder / ref);
            EXPECT_EQ(found->first.distorted, folder / test);
            EXPECT_EQ(found->first.source_info.path, folder / ref);
            EXPECT_EQ(found->first.distorted_info.path, folder / test);
        }
        return found;
    }

    Paths announced;
    Strings reads;
    test::FingerprintersOff reset;
};

TEST(MetricCache, RemuxedReferenceRequiresMatchingPicturesStreamAndTest) {
    Streams scores;
    scores.sample_pictures();
    const auto& folder = scores.folder;
    const auto saved = scores.put_pair();
    EXPECT_EQ(scores.reads, Strings{"pictures s.mkv"});
    const auto remux = folder.write("remux.mp4", "R/ref|mp4");
    scores.expect("t.mkv", "remux.mp4", Remux::miss);
    ASSERT_TRUE(scores.record());

    // Reject a known wrong stream or a different test before decoding any pictures.
    scores.expect("t.mkv", "t.mkv", Remux::miss);
    folder.write("new.mkv", "B/b|new");
    scores.expect("new.mkv", "remux.mp4", Remux::miss);
    folder.write("other.mp4", "X/ref|mp4");
    scores.expect("t.mkv", "other.mp4", Remux::miss, {"pictures other.mp4"});
    scores.expect("t.mkv", "remux.mp4", Remux::deferred, {"pictures remux.mp4"});
    scores.expect("t.mkv", "remux.mp4", Remux::hit, {"whole remux.mp4"});
    folder.write("edited.mp4", "R/different|mp4");
    scores.expect("t.mkv", "edited.mp4", Remux::miss, {"pictures edited.mp4", "whole edited.mp4"});
    scores.confirm("t.mkv", "remux.mp4");
    EXPECT_EQ(identity_of(saved)["source"]["confirmed"], json::array({file_identity(remux)}));

    // A malformed primary path still permits recording a newly verified remux.
    const auto moved = folder.write("moved.mp4", "R/ref|other");
    scores.expect("t.mkv", "moved.mp4", Remux::hit, {"pictures moved.mp4", "whole moved.mp4"});
    test::edit_json(saved / "identity.json", [](json& data) { data["source"]["path"] = 5; });
    scores.confirm("t.mkv", "moved.mp4");
    EXPECT_EQ(identity_of(saved)["source"]["confirmed"], json::array({file_identity(remux), file_identity(moved)}));
}

TEST(MetricCache, RawRemuxDefersTheWholeReadAndLoadsBothKindsOfScoreOnce) {
    Streams scores({"vmaf", "cvvdp"});
    auto& recipe = scores.request.recipe;
    recipe.test_rate = 24000.0 / 1001.0;
    const auto saved = scores.put_pair();
    EXPECT_TRUE(scores.reads.empty());
    EXPECT_FALSE(identity_of(saved)["distorted"].contains("stream"));
    ASSERT_TRUE(scores.wanted());
    const auto stamp = fs::last_write_time(saved / "identity.json");
    ASSERT_TRUE(scores.record());
    fs::last_write_time(saved / "identity.json", stamp);  // both writes in a single clock tick
    EXPECT_FALSE(scores.wanted());
    EXPECT_FALSE(scores.record());
    EXPECT_FALSE(scores.wanted("never saved.mkv"));
    EXPECT_EQ(scores.reads, (Strings{"prefix t.mkv", "whole t.mkv", "whole s.mkv"}));
    const auto identity = identity_of(saved);
    EXPECT_EQ(identity["distorted"]["rate"], "23.98");
    EXPECT_EQ(identity["distorted"]["stream_head"], "A");
    EXPECT_EQ(identity["distorted"]["stream"], "A/a");
    EXPECT_EQ(identity["source"]["stream"], "R/ref");
    EXPECT_EQ(identity["source"]["stream_format"], stream_fingerprint_format);

    scores.folder.write("t.265", "A/a|raw");
    EXPECT_FALSE(recipe.identity().contains("test_rate"));
    recipe.test_raw = true;
    EXPECT_DOUBLE_EQ(recipe.identity()["test_rate"].get<double>(), 23.976);
    scores.expect("t.265", "s.mkv", Remux::cancelled);
    scores.expect("t.265", "s.mkv", Remux::deferred, {"prefix t.265"});
    EXPECT_NE(scores.directory("t.265", "s.mkv"), saved);
    EXPECT_EQ(scores.reads, Strings{"prefix t.265"});
    {
        SCOPED_TRACE("cancelled with prefix in cache");
        scores.expect("t.265", "s.mkv", Remux::cancelled);
    }
    const auto found = scores.expect("t.265", "s.mkv", Remux::hit, {"whole t.265"});
    ASSERT_TRUE(found);
    const auto& metrics = found->first.metric_results;
    EXPECT_EQ(frame_of(metrics, "vmaf").values, scores.frame("vmaf").values);
    EXPECT_EQ(sequence_of(metrics).score, sequence_of(scores.result.metric_results).score);
    EXPECT_EQ(scores.directory("t.265", "s.mkv"), saved);
    EXPECT_EQ(scores.reads, Strings{"whole t.265"});
    EXPECT_EQ(scores.announced, Paths{scores.folder / "t.265"});
}

TEST(MetricCache, RejectWrongRateBeforePacketsAndWrongPrefixOrReferenceBeforeFullStream) {
    Streams scores;
    auto& recipe = scores.request.recipe;
    recipe.test_rate = 24;
    scores.put_pair();
    ASSERT_TRUE(scores.record());
    scores.folder.write("t.265", "A/a|raw");
    recipe.test_raw = true;
    recipe.test_rate = 25;
    scores.expect("t.265", "s.mkv", Remux::miss);
    recipe.test_rate = 24.003;  // Matches 24.00 at the saved precision.
    scores.expect("t.265", "s.mkv", Remux::hit, {"prefix t.265", "whole t.265"});

    recipe.test_raw = false;
    recipe.test_rate = 24;
    scores.folder.write("other.mkv", "B/b|mkv");
    scores.folder.write("other ref.mkv", "X/x|mkv");
    scores.folder.write("t.mp4", "A/a|mp4");
    scores.folder.write("zoned.mkv", "A/b|mkv");
    scores.expect("other.mkv", "s.mkv", Remux::miss, {"prefix other.mkv"});
    scores.expect("t.mp4", "other ref.mkv", Remux::miss, {"prefix t.mp4"});
    scores.expect("zoned.mkv", "s.mkv", Remux::miss, {"prefix zoned.mkv", "whole zoned.mkv"});
    scores.expect("t.mp4", "s.mkv", Remux::hit, {"whole t.mp4"});
}

TEST(MetricCache, MissingOrObsoleteStreamIdentityRequiresRecordingBeforeRemuxLookup) {
    Streams scores;
    scores.request.recipe.test_rate = 24;
    scores.folder.write("t.mp4", "A/a|mp4");
    const auto saved = scores.put_pair();
    ASSERT_TRUE(fs::remove(saved / "identity.json"));
    ASSERT_TRUE(scores.with_stream("t.mkv"));
    EXPECT_FALSE(fs::exists(saved / "identity.json"));
    EXPECT_FALSE(scores.wanted());
    scores.confirm("t.mkv");
    set_stream_fingerprinter(nullptr);
    ASSERT_TRUE(scores.wanted());
    EXPECT_FALSE(scores.record());
    ASSERT_TRUE(scores.wanted());
    scores.enable_stream_reads();
    EXPECT_TRUE(scores.wanted());
    scores.expect("t.mp4", "s.mkv", Remux::miss);
    ASSERT_TRUE(scores.record());
    EXPECT_EQ(identity_of(saved)["distorted"]["stream_format"], stream_fingerprint_format);
    scores.expect("t.mp4", "s.mkv", Remux::hit, {"prefix t.mp4", "whole t.mp4"});

    test::edit_json(saved / "identity.json", [](json& identity) { identity["distorted"].erase("stream_format"); });
    change_time(saved, 2s);
    SCOPED_TRACE("obsolete stream format");
    scores.expect("t.mp4", "s.mkv", Remux::miss);
    EXPECT_TRUE(scores.wanted());
    ASSERT_TRUE(scores.record());
    scores.expect("t.mp4", "s.mkv", Remux::hit);
    set_stream_fingerprinter(nullptr);
    EXPECT_FALSE(scores.with_stream("t.mp4"));
}

TEST(MetricCache, ChangedTimeRequiresWholeStreamAndOnlyVerifiedCopiesAreRemembered) {
    Streams scores;
    const auto saved = scores.put_pair();
    scores.copy("t.mkv", "test copy.mkv", 1h);
    scores.copy("s.mkv", "ref copy.mkv", 1h);
    EXPECT_FALSE(scores.load("test copy.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("t.mkv", "ref copy.mkv"));
    ASSERT_TRUE(scores.record());
    scores.expect("test copy.mkv", "s.mkv", Remux::deferred, {"prefix test copy.mkv"});
    scores.expect("test copy.mkv", "s.mkv", Remux::hit, {"whole test copy.mkv"});
    scores.expect("t.mkv", "ref copy.mkv", Remux::hit, {"whole ref copy.mkv"});

    // Simulate an edit outside the sampled bytes: same sampled hash, different full stream.
    for (const char* name : {"edited.mkv", "prefix.mkv"}) scores.copy("t.mkv", name, 1h);
    set_stream_fingerprinter([](const auto& file, int packets, const CancelToken&) -> optional<string> {
        if (file.filename() == "prefix.mkv") {
            EXPECT_GT(packets, 0);  // a mismatched prefix already rules out the copy
            return "B";
        }
        return packets ? "A" : "A/edited";
    });
    EXPECT_FALSE(scores.with_stream("prefix.mkv"));
    EXPECT_FALSE(scores.with_stream("edited.mkv"));
    scores.confirm("test copy.mkv");
    EXPECT_EQ(identity_of(saved)["distorted"]["confirmed"],
              json::array({file_identity(scores.folder / "test copy.mkv")}));
    set_stream_fingerprinter(nullptr);
    EXPECT_TRUE(scores.load("test copy.mkv", "s.mkv"));
    EXPECT_FALSE(scores.load("edited.mkv", "s.mkv"));
}

// FAT rounding can make two distinct saved times indistinguishable on either side.
TEST(MetricCache, AcceptRoundedTimeOnlyWhenUnambiguous) {
    StreamPair scores;
    const auto test = fine_time(scores.folder.write("t.mkv", "the test video"));
    const auto reference = fine_time(scores.folder.write("s.mkv", "the reference"));
    const auto first = scores.put_pair();
    const auto copy_at = [&](const string& from, const string& to, fs::file_time_type stamp) {
        fs::copy_file(scores.folder / from, scores.folder / to);
        fs::last_write_time(scores.folder / to, stamp);
    };
    copy_at("t.mkv", "fat.mkv", on_fat(test));
    copy_at("t.mkv", "later.mkv", test + 1s);
    copy_at("t.mkv", "next.mkv", on_fat(test) + 2s);
    EXPECT_TRUE(scores.with_stream("fat.mkv"));
    EXPECT_FALSE(scores.with_stream("later.mkv"));
    EXPECT_FALSE(scores.with_stream("next.mkv"));
    ASSERT_NE(scores.save_for_lookup("later.mkv", "s.mkv"), first);
    EXPECT_FALSE(scores.with_stream("fat.mkv"));
    scores.expect_fresh(scores.cache, "fat.mkv", "s.mkv", true);

    copy_at("s.mkv", "ref later.mkv", reference + 1s);
    copy_at("s.mkv", "ref fat.mkv", on_fat(reference));
    EXPECT_TRUE(scores.load("t.mkv", "ref fat.mkv"));
    ASSERT_NE(scores.save_for_lookup("t.mkv", "ref later.mkv"), first);
    EXPECT_FALSE(scores.load("t.mkv", "ref fat.mkv"));
    scores.expect_fresh(scores.cache, "t.mkv", "ref fat.mkv", false);

    copy_at("t.mkv", "exact.mkv", test);
    EXPECT_TRUE(scores.with_stream("exact.mkv"));
    int failed = 0;
    const test::FingerprintersOff reset;
    set_stream_fingerprinter(read_fixture_stream);
    ASSERT_TRUE(scores.record());
    // If reading the copy fails, matching size, samples and precise timestamp still suffice.
    copy_at("t.mkv", "dropped.mkv", test);
    set_stream_fingerprinter([&](const auto&, int, const CancelToken&) -> optional<string> {
        ++failed;
        return nullopt;
    });
    EXPECT_TRUE(scores.with_stream("dropped.mkv"));
    EXPECT_EQ(failed, 1);
}

struct Database {
    sqlite3* handle = nullptr;
    explicit Database(const fs::path& base) {
        EXPECT_EQ(sqlite3_open(platform::path_text(saved_index::file(base)).c_str(), &handle), SQLITE_OK);
    }
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;
    ~Database() { sqlite3_close(handle); }
};

TEST(MetricCache, LookupDuringWriteReadsCommittedIndexAndScanReadsDisk) {
    StreamPair scores(Strings{});
    const auto saved = scores.put_pair();
    scores.copy("t.mkv", "copy.mkv");
    ASSERT_EQ(scores.index().size(), 1U);
    test::edit_json(saved / "identity.json", [](json& data) { data["distorted"]["sampled"] = "changed"; });
    fs::copy(saved, scores.root() / "0000 made by another program");
    {
        const Database writer(scores.cache);
        ASSERT_EQ(sqlite3_exec(writer.handle, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr), SQLITE_OK);
        EXPECT_EQ(scores.directory("copy.mkv", "s.mkv"), saved);
        EXPECT_EQ(sqlite3_exec(writer.handle, "ROLLBACK", nullptr, nullptr, nullptr), SQLITE_OK);
    }
    const auto scan = scores.folder / "scan";
    fs::rename(scores.cache, scan);
    test::remove_index(scan);
    scores.cache = scan;
    EXPECT_FALSE(fs::exists(scores.directory("copy.mkv", "s.mkv")));
}

// The warm index, the index at a new location and a cold scan must agree.
struct LookupCase {
    string reference, test;
    fs::path expected;  // empty for a miss
};

void check_lookups(const StreamPair& scores, const vector<LookupCase>& cases) {
    const auto check = [&](const fs::path& base) {
        SCOPED_TRACE(platform::path_text(base));
        for (const auto& [ref, test, expected] : cases) {
            SCOPED_TRACE(ref + " / " + test);
            if (expected.empty()) {
                scores.expect_fresh(base, test, ref, true);
                continue;
            }
            StreamReads whole{.whole = true};
            const auto path = recipe_directory(base, scores.folder / ref, scores.folder / test,
                                               scores.request.recipe, &whole);
            EXPECT_EQ(path, base / "v2" / expected.filename());
            EXPECT_TRUE(fs::is_regular_file(path / "context.json"));
        }
    };
    check(scores.cache);
    const auto indexed = scores.folder / "indexed";
    fs::rename(scores.cache, indexed);
    ASSERT_TRUE(fs::exists(saved_index::file(indexed)));
    check(indexed);
    const auto files = scores.folder / "files";
    fs::rename(indexed, files);
    test::remove_index(files);
    check(files);
    EXPECT_FALSE(fs::exists(saved_index::file(files)));
}

TEST(MetricCache, IndexedAndScannedLookupsDistinguishRemuxesAndRenamedPairs) {
    Streams scores({"psnr"});
    scores.sample_pictures();
    scores.result.source_info.path = scores.folder / "s.mkv";
    scores.result.distorted_info.path = scores.folder / "t.mkv";
    scores.folder.write("s2.mkv", "S/ref|mkv");
    const auto first = scores.save_for_lookup("t.mkv", "s.mkv");
    scores.result.source_info.path = scores.folder / "s2.mkv";
    const auto second = scores.save("t.mkv", "s2.mkv");
    ASSERT_NE(first, second);
    ASSERT_TRUE(scores.record());
    ASSERT_EQ(scores.index().size(), 2U);
    fs::create_directories(scores.folder / "moved");
    for (auto name : {"s.mkv", "t.mkv"}) scores.copy(name, string("moved/") + name);
    scores.copy("t.mkv", "renamed.mkv");
    scores.copy("s2.mkv", "copy.mkv");
    scores.expect("renamed.mkv", "copy.mkv", Remux::hit,
                  {"whole copy.mkv", "prefix renamed.mkv", "whole renamed.mkv"});
    scores.folder.write("remux.mp4", "R/ref|mp4");
    scores.folder.write("other.mp4", "X/ref|mp4");
    check_lookups(scores, {{"s.mkv", "renamed.mkv", first},
                           {"moved/s.mkv", "moved/t.mkv", first},
                           {"remux.mp4", "t.mkv", first},
                           {"copy.mkv", "renamed.mkv", second},
                           {"other.mp4", "t.mkv", {}}});
}

TEST(MetricCache, IndexedAndScannedLookupsIgnoreDeletedFoldersButFindLegacyPairs) {
    StreamPair scores(Strings{});
    const auto gone = scores.save("gone.mkv", "ref.mkv");
    const auto legacy = scores.put_pair();
    ASSERT_TRUE(fs::remove(legacy / "identity.json"));
    ASSERT_EQ(scores.index().size(), 2U);
    fs::remove_all(gone);
    fs::create_directories(scores.folder / "moved");
    for (auto name : {"s.mkv", "t.mkv"}) fs::rename(scores.folder / name, scores.folder / "moved" / name);
    scores.copy("gone.mkv", "renamed.mkv");
    scores.folder.write("other.mkv", "larger test");
    check_lookups(scores, {{"ref.mkv", "renamed.mkv", {}},
                           {"moved/s.mkv", "moved/t.mkv", legacy},
                           {"moved/s.mkv", "other.mkv", {}}});
}

#ifdef _WIN32
TEST(MetricCache, LockedPendingIdentityCannotUseOldIndexRow) {
    StreamPair scores(Strings{});
    const auto original = scores.put_pair();
    auto& folder = scores.folder;
    scores.copy("t.mkv", "t renamed.mkv");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto copy = folder / "copy";
    fs::copy(scores.cache, copy, fs::copy_options::recursive);
    const auto copied = copy / "v2" / original.filename();
    const auto name = platform::path_text(original.filename());
    const auto indexed = saved_index::records(copy, {name}, {});
    ASSERT_TRUE(indexed);
    ASSERT_EQ(indexed->size(), 1U);
    ASSERT_EQ(indexed->front().name, name);
    ASSERT_EQ(json::parse(indexed->front().identity), identity_of(original));
    StreamReads whole{.whole = true};
    const auto lookup = [&](const fs::path& base) {
        return recipe_directory(base, folder / "s.mkv", folder / "t renamed.mkv", scores.request.recipe, &whole);
    };
    // Warm only the original. The copied index must answer independently.
    ASSERT_EQ(lookup(scores.cache), original);
    for (const auto& directory : {original, copied}) {
        SCOPED_TRACE(platform::path_text(directory));
        cache_parts::FolderEdit edit(directory);
        test::edit_json(directory / "identity.json", [](json& identity) {
            identity["distorted"]["path"] = "elsewhere.mkv:1:1";
            identity["distorted"]["sampled"] = "another";
        });
        if (directory == original) edit.changed(directory);  // a local update also invalidates the in-memory listing
        const HeldFile held(directory / "identity.json");
        ASSERT_TRUE(held.open());
        EXPECT_FALSE(fs::exists(lookup(directory == original ? scores.cache : copy)));
    }
}

// Remove leftover change markers for manually deleted folders, even ones without an index row.
TEST(MetricCache, ALeftoverMarkOfAFolderRemovedByHandIsDropped) {
    const StreamPair scores(Strings{});
    const auto& cache = scores.cache;
    const auto indexed = scores.save("a.mp4");
    ASSERT_EQ(scores.index().size(), 1U);
    const auto unindexed = cache / "v2" / "0000 made by another program";
    fs::copy(indexed, unindexed);
    // Inspect the marks directly. A listing here would retry the locked folders.
    const auto check_marks = [&](const StringSet& expected) {
        const Database db(cache);
        sqlite3_stmt* statement = nullptr;
        const int status = sqlite3_prepare_v2(db.handle, "SELECT name, open FROM folder_state", -1, &statement, nullptr);
        std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> rows(statement, sqlite3_finalize);
        ASSERT_EQ(status, SQLITE_OK);
        StringSet marked;
        int step;
        while ((step = sqlite3_step(rows.get())) == SQLITE_ROW) {
            const auto* name = sqlite3_column_text(rows.get(), 0);
            ASSERT_NE(name, nullptr);
            marked.emplace(reinterpret_cast<const char*>(name));
            EXPECT_GT(sqlite3_column_int(rows.get(), 1), 0);
        }
        ASSERT_EQ(step, SQLITE_DONE);
        EXPECT_EQ(marked, expected);
    };
    {
        const HeldFile first(indexed / "context.json");
        ASSERT_TRUE(first.open());
        const HeldFile second(unindexed / "context.json");
        ASSERT_TRUE(second.open());
        saved_index::changed(Paths{indexed, unindexed});
    }
    check_marks({platform::path_text(indexed.filename()), platform::path_text(unindexed.filename())});
    fs::remove_all(indexed);
    fs::remove_all(unindexed);

    const auto listed = saved_index::comparisons(cache);
    ASSERT_TRUE(listed);
    EXPECT_TRUE(listed->empty());
    check_marks({});
}
#endif

TEST(MetricCache, RepairMalformedReferenceIdentityWithoutReusingAnUnverifiedCopy) {
    StreamPair scores;
    const auto saved = scores.put_pair();
    ASSERT_EQ(scores.index().size(), 1U);
    test::edit_json(saved / "identity.json", [](json& identity) { identity["source"] = nullptr; });
    saved_index::changed(saved);
    EXPECT_FALSE(fs::exists(scores.cache / "saved_results.stale"));
    const auto rows = scores.index();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_TRUE(rows.front().source_identity.empty());
    scores.copy("s.mkv", "copy.mkv");
    EXPECT_FALSE(scores.load("t.mkv", "copy.mkv"));
    ASSERT_EQ(scores.put_pair(), saved);
    EXPECT_EQ(identity_of(saved)["source"]["path"], file_identity(scores.folder / "s.mkv"));
    EXPECT_TRUE(scores.load("t.mkv", "copy.mkv"));
}

// #205. Reuse both forms of a recorded reference fingerprint until the file changes.
TEST(MetricCache, ReuseRecordedPicturesAndStreamAcrossSavesAndComparisons) {
    // Only context and identity participate in fingerprint reuse. Keep every save
    // on the real store_result path without writing an unrelated score archive.
    Streams scores(Strings{});
    const auto first = scores.put_pair();
    test::edit_json(first / "identity.json", [](json& identity) {
        identity["source"].update({{"video", "recorded pictures"}, {"stream", "recorded stream"},
                                   {"stream_format", stream_fingerprint_format}});
    });
    const auto moved = scores.folder.write("moved.mp4", "R/ref|other");
    scores.sample_pictures();
    ASSERT_EQ(scores.put_pair(), first);
    const auto preserved = identity_of(first).at("source");
    EXPECT_EQ(preserved.at("video"), "recorded pictures");
    EXPECT_EQ(preserved.at("stream"), "recorded stream");
    const auto second = scores.save("next.mkv", "s.mkv");
    ASSERT_TRUE(scores.record("next.mkv"));
    fingerprint_ahead(scores.folder / "s.mkv", scores.cache, CancelToken());
    const auto source = identity_of(second).at("source");
    EXPECT_EQ(source.at("stream"), "recorded stream");
    EXPECT_EQ(source.at("video"), "recorded pictures");
    EXPECT_EQ(scores.reads, (Strings{"prefix next.mkv", "whole next.mkv"}));

    // A reference confirmed by another process may also supply its whole stream.
    test::edit_json(first / "identity.json", [&](json& data) {
        data["source"]["confirmed"] = json::array({file_identity(moved)});
    });
    cache_parts::recorded_changed(first);
    const auto other = scores.save("u.mkv", "moved.mp4");
    EXPECT_EQ(identity_of(other)["source"]["stream"], "recorded stream");
    EXPECT_EQ(scores.reads, (Strings{"prefix next.mkv", "whole next.mkv", "pictures moved.mp4"}));
    scores.reads.clear();
    touch(scores.folder / "s.mkv", "X/new reference|mkv");
    const auto changed = scores.put_pair();
    EXPECT_EQ(scores.reads, Strings{"pictures s.mkv"});
    const auto replaced = identity_of(changed).at("source");
    EXPECT_EQ(replaced.at("video"), "X");
    EXPECT_FALSE(replaced.contains("stream"));
}

// Both browsing and lookup must reject malformed fields with no valid fallback.
TEST(MetricCache, ADamagedSavedFieldReadsAsSavedOrNotAtAll) {
    Cache scores;
    scores.request.recipe.leads.source = 36;
    scores.request.recipe.scale_direction = ScaleDirection::distorted_to_source;
    scores.result.leads.source = 36;
    scores.result.scale_direction = ScaleDirection::distorted_to_source;
    const auto saved = scores.store();
    JsonEdits context{saved / "context.json"};
    const auto original = context.data;
    ASSERT_TRUE(original.at("recipe").contains("lead_frames"));
    const auto check = [&](const json& patch, bool expected) {
        SCOPED_TRACE(patch.dump());
        if (!patch.empty()) {
            context.data = original;
            context.publish(patch);
        }
        saved_index::changed(saved);
        const auto list = scores.list();
        const optional<CachedComparison> listed = list.empty() ? nullopt : load_saved_comparison(list.at(0));
        for (const auto& answer : {listed, scores.lookup()}) {
            ASSERT_EQ(answer.has_value(), expected);
            if (!expected) continue;
            EXPECT_EQ(answer->first.leads.source, 36);
            EXPECT_EQ(answer->first.scale_direction, ScaleDirection::distorted_to_source);
        }
    };
    check(json::object(), true);
    check({{"recipe", {{"lead_frames", "36"}}}}, false);
    check({{"scale_direction", 5}}, true); // recover from the recipe
    check({{"scale_direction", 5}, {"recipe", {{"scale_direction", "sideways"}}}}, false);
    check({{"compared_frame_count", "72"}}, false);
}

TEST(MetricCache, ConcurrentReadersShareOneRetryAfterCancelledFingerprint) {
    StreamPair scores(Strings{});
    const auto source = scores.folder.write("s.mkv", "reference");
    CancelToken stop;
    std::atomic<int> decodes = 0;
    const test::FingerprintersOff reset;
    set_video_fingerprinter([&](const auto&, const CancelToken&) -> optional<string> {
        const int attempt = ++decodes;
        if (attempt == 1) {
            stop.cancel();
            return "discard even if decoding finished";
        }
        return "retry " + std::to_string(attempt - 1);
    });
    fingerprint_ahead(source, scores.cache, stop);
    ASSERT_TRUE(stop.cancelled());
    ASSERT_EQ(decodes.load(), 1);

    // Model the cancelled owner's handoff. Only a reader that actually joins the
    // pending result can execute this deferred completion. A late reader may hit
    // the cache, so check the cached path explicitly after both readers finish.
    auto& known = cache_parts::known_files();
    const auto identity = file_identity(source);
    using Answer = optional<optional<string>>;
    auto successful = std::async(std::launch::deferred, [&]() -> Answer {
        {
            const std::lock_guard lock(known.mutex);
            known.video_pending.erase(identity);
        }
        // Let the real reader publish the retry, including its cache entry.
        return cache_parts::video_of(source);
    }).share();
    auto cancelled = std::async(std::launch::deferred, [&]() -> Answer {
        const std::lock_guard lock(known.mutex);
        known.video_pending.at(identity) = successful;
        return nullopt;
    }).share();
    {
        const std::lock_guard lock(known.mutex);
        ASSERT_TRUE(known.video_pending.emplace(identity, cancelled).second);
    }
    {
        // Deferred callbacks borrow local variables. Even an exception in
        // either reader must not leave them in the next test's cache.
        struct PendingEntry {
            cache_parts::KnownFiles& files;
            const string& key;
            ~PendingEntry() {
                const std::lock_guard lock(files.mutex);
                files.video_pending.erase(key);
            }
        } const pending{known, identity};

        std::latch start(2);
        const auto retry = [&] {
            start.arrive_and_wait();
            return cache_parts::video_of(source);
        };
        auto background = std::async(std::launch::async, retry);
        EXPECT_EQ(retry(), "retry 1");
        EXPECT_EQ(background.get(), "retry 1");
        EXPECT_EQ(cancelled.wait_for(0s), std::future_status::ready);
        EXPECT_EQ(successful.wait_for(0s), std::future_status::ready);
        const std::lock_guard lock(known.mutex);
        EXPECT_FALSE(known.video_pending.contains(identity));
    }
    EXPECT_EQ(cache_parts::video_of(source), "retry 1");
    EXPECT_EQ(identity_of(scores.put_pair())["source"]["video"], "retry 1");
    EXPECT_EQ(decodes.load(), 2);
}

// External changes require a modified directory time. Our own saves invalidate the listing immediately.
TEST(MetricCache, ListingRecognizesLocalSavesAndExternalChanges) {
    StreamPair scores(Strings{});
    const auto& folder = scores.folder;
    for (const string name : {"t", "u", "w"}) {
        folder.write(name, name);
        scores.copy(name, name + " copy");
    }
    const auto local = scores.save("t");
    const auto base = std::exchange(scores.cache, folder / "external");
    const auto elsewhere = scores.save("u");
    scores.cache = base;
    const auto root = scores.root();
    ASSERT_EQ(scores.directory("t copy"), local);
    const auto stamp = fs::last_write_time(root);
    const auto external = root / elsewhere.filename();
    fs::rename(elsewhere, external);
    fs::last_write_time(root, stamp);
    EXPECT_NE(scores.directory("u copy"), external);
    fs::last_write_time(root, stamp + 1s);
    EXPECT_EQ(scores.directory("u copy"), external);

    const auto recent = scores.save("w");
    fs::last_write_time(root, stamp + 1s);
    EXPECT_EQ(scores.directory("w copy"), recent);
    fs::remove_all(local);
    fs::last_write_time(root, stamp + 1s);
    EXPECT_NE(scores.directory("t copy"), local);

    // A warm entry should not re-parse the unchanged folder.
    const auto identity = recent / "identity.json";
    ASSERT_EQ(scores.directory("w copy"), recent);
    const auto length = fs::file_size(identity);
    ASSERT_GT(length, 0u);
    test::write_verified_fixture(identity, string(static_cast<std::size_t>(length), ' '));
    EXPECT_EQ(scores.directory("w copy"), recent);
}

TEST(MetricCache, RawPicturesRecordAnEmptyStreamButFailuresAndMissingReferencesStayAbsent) {
    Streams scores(Strings{});
    scores.folder.write("raw.y4m", "|reference");
    scores.folder.write("test.y4m", "|test");
    scores.folder.write("broken.mkv", "!|unreadable");
    const auto raw = scores.save("test.y4m", "raw.y4m");
    const auto broken = scores.save("t.mkv", "broken.mkv");
    const auto missing = scores.save("u.mkv", "gone.mkv");
    const auto gone = file_identity(scores.folder / "gone.mkv");
    ASSERT_TRUE(fs::remove(scores.folder / "gone.mkv"));

    const auto check = [&](const string& test, const fs::path& saved, const string& reference,
                           optional<string> source_stream, const string& test_stream) {
        SCOPED_TRACE(test);
        EXPECT_TRUE(scores.record(test));
        EXPECT_FALSE(scores.wanted(test));
        EXPECT_FALSE(scores.record(test));
        const auto identity = identity_of(saved);
        const auto& source = identity.at("source");
        EXPECT_EQ(source.at("path"), reference);
        if (source_stream) {
            EXPECT_EQ(source.at("stream"), *source_stream);
        } else {
            EXPECT_FALSE(source.contains("stream"));
        }
        EXPECT_EQ(identity.at("distorted").at("stream"), test_stream);
    };
    check("test.y4m", raw, file_identity(scores.folder / "raw.y4m"), "", "");
    check("t.mkv", broken, file_identity(scores.folder / "broken.mkv"), nullopt, "A/a");
    check("u.mkv", missing, gone, nullopt, "u.mkv");
    EXPECT_EQ(scores.reads, (Strings{"prefix test.y4m", "whole test.y4m", "whole raw.y4m",
                                     "prefix t.mkv", "whole t.mkv", "whole broken.mkv",
                                     "prefix u.mkv", "whole u.mkv"}));
}

TEST(MetricCache, CancelledStreamRecordingCanRetryButCannotPublishAnEditedTest) {
    Streams scores(Strings{});
    const auto saved = scores.put_pair();
    const auto before = identity_of(saved);
    CancelToken stop;
    const auto test = scores.folder / "t.mkv";
    EXPECT_FALSE(record_streams(scores.cache, test, stop, [&](const auto&) { stop.cancel(); }));
    EXPECT_TRUE(stop.cancelled());
    EXPECT_EQ(scores.reads, Strings{"prefix t.mkv"});
    EXPECT_EQ(identity_of(saved), before);
    ASSERT_TRUE(scores.wanted());
    EXPECT_FALSE(record_streams(scores.cache, test, {}, [&](const auto& path) {
        if (path == test) touch(test, "A/different|mkv");
    }));
    EXPECT_EQ(scores.reads, (Strings{"prefix t.mkv", "whole t.mkv", "whole s.mkv"}));
    EXPECT_EQ(identity_of(saved), before);
}

TEST(MetricCache, ANewStreamDropsConfirmationsFromBothRecordingAndResaving) {
    Streams scores(Strings{});
    const auto saved = scores.put_pair();
    const auto add_confirmation = [&](const string& stream) {
        test::edit_json(saved / "identity.json", [&](json& identity) {
            auto& test = identity["distorted"];
            test["confirmed"] = json::array({file_identity(scores.folder / "s.mkv")});
            if (!stream.empty()) {
                test["stream"] = stream;
                test["stream_head"] = stream;
                test["stream_format"] = stream_fingerprint_format;
            }
        });
        cache_parts::recorded_changed(saved);
    };
    const auto check_stream = [&](const char* action) {
        SCOPED_TRACE(action);
        const auto identity = identity_of(saved);
        const auto& test = identity.at("distorted");
        EXPECT_EQ(test.at("stream"), "A/a");
        EXPECT_FALSE(test.contains("confirmed"));
    };
    add_confirmation("");
    ASSERT_TRUE(scores.record());
    check_stream("record");
    add_confirmation("older");
    ASSERT_EQ(scores.put_pair(), saved);
    check_stream("resave");
}

// Prior to v3.2 a cover image could be recorded as the video stream.
TEST(MetricCache, PossibleCoverArtCannotConfirmAnAlternatePath) {
    Streams saved(Strings{});
    const fs::path folder = saved.save("a.mp4", "s.mkv");
    const fs::path other = saved.folder / "b.mp4";
    touch(other, string(3000, 'b'));
    JsonEdits context{folder / "context.json"}, identity{folder / "identity.json"};
    const auto confirmed = json::array({file_identity(other)});
    const auto finds_other = [&](const string& codec, const string& stream) {
        if (context.data.at("distorted_info").at("codec_name") != codec)
            context.publish({{"distorted_info", {{"codec_name", codec}}}});
        if (identity.data.at("distorted").value("stream", "") != stream)
            identity.publish({{"distorted", {{"stream", stream}, {"stream_head", stream},
                                              {"stream_format", stream_fingerprint_format}, {"confirmed", confirmed}}}});
        cache_parts::recorded_changed(folder);
        return recipe_directory(saved.cache, saved.folder / "s.mkv", other, saved.request.recipe) == folder;
    };
    VideoInfo info = video_info_from_dict(context.data.at("distorted_info"));
    info.codec_name = "av1";
    EXPECT_FALSE(finds_other("av1", stream_fingerprint_of(string(digest_of_nothing), info, 0)));
    EXPECT_TRUE(finds_other("av1", "a stream of its own"));
    EXPECT_TRUE(finds_other("hevc", "a stream"));
    EXPECT_FALSE(finds_other("wmv2", "a stream"));
    ASSERT_TRUE(saved.record("a.mp4"));
    const auto again = identity_of(folder)["distorted"];
    EXPECT_EQ(again["stream"], "a.mp4");
    EXPECT_FALSE(again.contains("confirmed"));
    EXPECT_FALSE(saved.wanted("a.mp4"));  // trusted from now on
}

#ifdef _WIN32
// The codec in context.json is needed to rule out a cover image.
TEST(MetricCache, AStreamIsKeptWhileItsContextCannotBeRead) {
    Streams saved(Strings{});
    const fs::path folder = saved.save("a.mp4", "s.mkv");
    test::edit_json(folder / "identity.json", [](json& identity) {
        identity["distorted"].update(
            {{"stream", "a stream"}, {"stream_head", "a stream"}, {"stream_format", stream_fingerprint_format}});
    });
    const auto identity = identity_of(folder);
    HeldFile held(folder / "context.json");
    ASSERT_TRUE(held.open());
    cache_parts::FolderEdit edit(folder);
    cache_parts::record_identity(edit, folder, saved.folder / "s.mkv", saved.folder / "a.mp4", saved.request.recipe,
                                 false);
    cache_parts::note_confirmed(folder, cache_parts::VideoSide::test, "another path");
    EXPECT_FALSE(cache_parts::record_confirmed(folder));
    EXPECT_THROW(cache_parts::rewrite_saved_paths(edit, folder, saved.folder / "s.mkv", nullopt),
                 std::runtime_error);
    held.release();
    EXPECT_EQ(identity_of(folder), identity);
}
#endif

TEST(MetricCache, MovedPathsKeepWhatThisVersionDoesNotKnow) {
    const StreamPair scores(Strings{});
    const auto& folder = scores.folder;
    const auto saved = scores.put_pair();
    test::edit_json(saved / "context.json", [](json& data) { data["later"] = {1, nullptr}; });
    test::edit_json(saved / "identity.json", [](json& data) {
        data["later"] = {1, nullptr};
        data["source"]["later"] = "kept";
    });
    json identity = identity_of(saved);
    json context = test::read_json(saved / "context.json");
    const fs::path moved = folder.write("moved.mkv", "s.mkv");

    cache_parts::FolderEdit edit(saved);
    cache_parts::rewrite_saved_paths(edit, saved, moved, nullopt);

    identity["source"]["path"] = file_identity(moved);
    context["source"] = context["source_info"]["path"] = platform::path_text(moved);
    EXPECT_EQ(identity_of(saved), identity);
    EXPECT_EQ(test::read_json(saved / "context.json"), context);
}

// Identical packets can decode differently when the container changes colour or geometry.
TEST(MetricCache, StreamIdentityFollowsEffectiveColourSizeAndShape) {
    const Strings command = stream_fingerprint_command("t.mp4", "h264", "ffmpeg", 0);
    const auto bsf = std::find(command.begin(), command.end(), "-bsf:v");
    ASSERT_NE(bsf, command.end());
    ASSERT_NE(bsf + 1, command.end());
    EXPECT_NE(std::find(command.begin(), command.end(), "0:V:0"), command.end());  // never a cover
    EXPECT_EQ(*(bsf + 1), "noise=drop=lt(pts\\,0)*gt(pts\\,nopts),h264_mp4toannexb,filter_units=pass_types=1-5");

    const auto fingerprint = [](const VideoInfo& video) { return stream_fingerprint_of(string(64, 'a'), video, 0); };
    VideoInfo untagged;
    untagged.codec_name = "h264";
    untagged.pix_fmt = "yuv420p";
    const auto tagged = [&](const char* tag) {
        auto video = untagged;
        video.color_space = video.color_primaries = video.color_transfer = tag;
        return video;
    };
    const auto bt709 = tagged("bt709");
    const auto changed = [&](VideoInfo video, auto field, auto value) {
        video.*field = value;
        return fingerprint(video);
    };
    const auto colour = fingerprint(bt709);
    EXPECT_NE(fingerprint(tagged("smpte170m")), colour);
    EXPECT_NE(fingerprint(untagged), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_space, "smpte170m"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_primaries, "smpte170m"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_transfer, "smpte170m"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::chroma_location, "center"), colour);
    EXPECT_NE(changed(bt709, &VideoInfo::color_range, "pc"), colour);
    EXPECT_EQ(changed(bt709, &VideoInfo::color_range, "tv"), colour);

    auto full = untagged;
    full.width = 1920;
    full.height = 1080;
    const auto shape = fingerprint(full);
    EXPECT_NE(changed(full, &VideoInfo::width, 1904), shape);
    EXPECT_NE(changed(full, &VideoInfo::height, 1072), shape);
    EXPECT_NE(changed(full, &VideoInfo::sar, "4:3"), shape);
    EXPECT_EQ(changed(full, &VideoInfo::sar, "0:1"), shape);
}

TEST(MetricCache, BitrateByContentDistinguishesUnknownUnreadAndLegacyFrameTypes) {
    const test::Folder folder;
    const auto cache = folder / "cache";
    SavedBitrate bitrate;
    auto& info = bitrate.info;
    info.path = folder / "a.mkv";
    info.codec_name = "h264";
    info.width = 1920;
    info.height = 1080;
    info.fps = 24;
    info.duration = 0.125;
    constexpr double step = 1.0 / 24;
    bitrate.data = bitrate_data(info.path, {0.0, step, 2 * step}, {step, step, step},
                                {90000, 1200, 3400000000LL}, {true, false, false});
    const auto read = [&](const string& hash) { return saved_bitrate_of_file(cache, hash, folder / "moved.mkv"); };
    using Types = vector<std::uint8_t>;
    for (const auto& [key, types] : vector<std::pair<string, optional<Types>>>{
             {"read", Types{1, 2, 3}}, {"unread", nullopt}, {"unknown", Types{}}}) {
        SCOPED_TRACE(key);
        bitrate.frame_types = types;
        save_bitrate(cache, key, bitrate);
        const auto moved = read(key);
        ASSERT_TRUE(moved);
        EXPECT_EQ(moved->info.path, folder / "moved.mkv");
        EXPECT_EQ(moved->info.codec_name, info.codec_name);
        EXPECT_EQ(moved->data.times, bitrate.data.times);
        EXPECT_EQ(moved->data.sizes, bitrate.data.sizes);
        EXPECT_EQ(moved->data.keyframes, bitrate.data.keyframes);
        EXPECT_EQ(moved->frame_types, types);
    }
    EXPECT_FALSE(read("other"));
    EXPECT_FALSE(read(""));
    // Before #205 the file had neither a complete set of frame types nor a file identity.
    const auto dir = bitrate_store_folder(cache);
    patch_metadata(dir / "unknown.npz", [](json& fields) {
        fields.erase("frame_types_whole");
        fields.erase("identity");
    }, dir / "legacy.npz");
    const auto legacy = read("legacy");
    ASSERT_TRUE(legacy);
    EXPECT_FALSE(legacy->frame_types);
    EXPECT_EQ(legacy->data.sizes, bitrate.data.sizes);

    info.path = folder.write("b.mkv", "b");
    save_bitrate(cache, "b", bitrate);
    copy_keeping_time(info.path, folder / "moved.mkv");
    EXPECT_FALSE(read("legacy"));
    EXPECT_TRUE(read("b"));
    change_time(folder / "moved.mkv", 1h);
    EXPECT_FALSE(read("b"));
    EXPECT_GT(cache_summary(cache).bytes, 0U);
    clear_saved_results(cache);
    EXPECT_FALSE(fs::exists(dir));
    EXPECT_EQ(cache_summary(cache).bytes, 0U);
}

// The Bitrate tab reads the current file. A comparison export needs the file as scored.
TEST(MetricCache, AComparisonsSavedBitrateIsOfItsOwnFile) {
    const Cache scores;
    const auto saved = scores.store();
    const auto& video = scores.distorted;
    const auto hash = save_test_bitrate(scores, saved, video);
    const auto stats = [&](SavedBitrateStats* memo = nullptr) {
        return saved_bitrate_stats(scores.cache, saved, false, memo);
    };
    // After a replacement, saved show still reports the original. The Bitrate tab needs a new reading.
    change_time(video, 1h);
    EXPECT_FALSE(saved_bitrate_of_file(scores.cache, hash, video));
    const auto report = scores.folder / "show.json";
    const auto request = cli::parse_arguments({"saved", "show", saved.filename().string(), "--no-settings",
                                               "--cache-dir", platform::path_text(scores.cache),
                                               "--json", platform::path_text(report), "--quiet"});
    ASSERT_EQ(cli::saved(request.saved, Settings{}), cli::exit_ok);
    const auto videos = test::read_json(report).at("videos");
    ASSERT_EQ(videos.size(), 1U);
    EXPECT_EQ(videos.at(0).at("bitrate").at("bytes"), 1000);
    EXPECT_EQ(stats().value().bytes, 1000);
    SavedBitrateStats known, fresh;
    EXPECT_EQ(stats(&known).value().bytes, 1000);
    ASSERT_EQ(known.size(), 1U);
    save_test_bitrate(scores, saved, video, 2000);
    EXPECT_FALSE(stats());
    EXPECT_EQ(stats(&known).value().bytes, 1000);  // already memoized for the original identity
    EXPECT_FALSE(stats(&fresh));
    EXPECT_TRUE(fresh.empty());  // a failed lookup must remain retryable

    // Same sampled hash, different file confirmation. Reuse must now find the new reading.
    test::edit_json(saved / "identity.json", [&video](json& identity) {
        identity["distorted"]["confirmed"] = json::array({file_identity(video)});
    });
    EXPECT_TRUE(saved_file_at(saved, false, video));
    EXPECT_EQ(stats().value().bytes, 2000);
    EXPECT_EQ(stats(&known).value().bytes, 2000);
    EXPECT_EQ(stats(&fresh).value().bytes, 2000);
    EXPECT_EQ(known.size(), 2U);
    fs::remove(saved / "identity.json");
    EXPECT_FALSE(stats(&known));
}

}  // namespace
}  // namespace vml
