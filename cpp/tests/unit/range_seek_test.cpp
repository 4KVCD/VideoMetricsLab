// A picture's number from its timestamp (range_seek.h): what a seek's correctness
// rests on, in the timestamps real containers give.
#include "vml/range_seek.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "vml/film_grain_detect.h"
#include "vml/frame_range.h"
#include "vml/gpu_frames.h"

namespace vml {

namespace {

constexpr Rational milliseconds{1, 1000};
constexpr Rational film{24000, 1001};

// A Matroska file's rounded timestamp of picture `number`, at the film rate.
long long matroska_pts(long long number, long long first) {
    return first + (number * 1001 + 12) / 24;
}

}  // namespace

TEST(RangeSeek, NumbersRoundedTimestampsAcrossAFilm) {
    for (const long long number : {0LL, 1LL, 24LL, 14400LL, 151918LL}) {
        EXPECT_EQ(picture_number_at(matroska_pts(number, 42), 42, milliseconds, film), number);
    }
}

TEST(RangeSeek, RefusesATimestampBetweenPictures) {
    EXPECT_EQ(picture_number_at(42 + 20, 42, milliseconds, film), -1);  // half a picture on
    EXPECT_EQ(picture_number_at(0, 42, milliseconds, film), -1);        // before the first
}

TEST(RangeSeek, GridNeedsEveryPicture) {
    const long long last = matroska_pts(151918, 0);
    EXPECT_TRUE(pictures_fill_grid(0, last, 151919, milliseconds, film));
    EXPECT_FALSE(pictures_fill_grid(0, last, 151918, milliseconds, film));  // one dropped
    EXPECT_FALSE(pictures_fill_grid(0, last, 170507, milliseconds, film));  // a stale tag's count
    EXPECT_FALSE(pictures_fill_grid(0, last, 0, milliseconds, film));
}

// A seek aims at the range's first picture, counted from the file's start as -ss
// counts (a video starting 32 ms in): past it by less than half a picture, so a
// keyframe there is reached and the next picture is not; then two seconds early.
TEST(RangeSeek, SeeksOnlyLateEnoughAimingAtTheRange) {
    EXPECT_FALSE(seek_is_worthwhile(719, film));
    EXPECT_TRUE(seek_is_worthwhile(14400, film));
    const std::array<double, 2> aims = seek_aims(0.032, 14400, film);
    const double picture = (aims[0] - 0.032) * 24000 / 1001;
    EXPECT_GT(picture, 14400.0);
    EXPECT_LT(picture, 14400.5);
    EXPECT_NEAR(aims[1], aims[0] - 2, 1e-9);
}

// FFmpeg keeps a seeked video's pictures by their timestamps: half a picture before
// each cut, from the file's first picture, whose timestamp need not be 0.
TEST(RangeSeek, FfmpegCutsHalfAPictureBeforeTheRange) {
    const RangeSeek seek{598.0, 42, milliseconds, Rational{25, 1}};
    FrameRange range;
    range.decode_start = 15000;
    range.decode_end = 15125;
    EXPECT_EQ(range_trim_filter(range), "trim=start_frame=15000:end_frame=15125");
    EXPECT_EQ(range_trim_filter(range, seek), "trim=start=600.022000:end=605.022000");
    range.decode_end.reset();
    EXPECT_EQ(range_trim_filter(range, seek), "trim=start=600.022000");
}

TEST(RangeSeek, FfmpegInputOptionsFollowTheVideosOwn) {
    const std::vector<std::string> own{"-export_side_data", "film_grain"};
    EXPECT_EQ(with_seek(own, std::nullopt), own);
    const std::vector<std::string> seeking{"-export_side_data", "film_grain", "-copyts", "-noaccurate_seek",
                                           "-ss",               "598.000000000"};
    EXPECT_EQ(with_seek(own, RangeSeek{598.0, 0, milliseconds, Rational{25, 1}}), seeking);
}

namespace {

// Picture numbers 0 to `count` - 1 in decode order, as a B-pyramid of four feeds them: 0 4 2 1 3 8 6 5 7 ...
std::vector<long long> pyramid_order(long long count) {
    std::vector<long long> order{0};
    for (long long anchor = 4; anchor - 3 < count; anchor += 4) {
        for (const long long number : {anchor, anchor - 2, anchor - 3, anchor - 1}) {
            if (number < count) {
                order.push_back(number);
            }
        }
    }
    return order;
}

// The verdict once `numbers` are added as shown pictures of a film from timestamp 42; `ends` adds the file's end.
PicturesBeforeRange::Verdict read_pictures(PicturesBeforeRange& proof, const std::vector<long long>& numbers,
                                           bool ends) {
    PicturesBeforeRange::Verdict verdict = PicturesBeforeRange::Verdict::reading;
    for (const long long number : numbers) {
        verdict = proof.add(matroska_pts(number, 42), true);
    }
    return ends ? proof.end() : verdict;
}

}  // namespace

// The pictures up to the range's first, reordered as decoded, are read; nothing near the file's end is needed.
TEST(PicturesBeforeRange, ProvesThroughReordering) {
    PicturesBeforeRange proof(1000, milliseconds, film, 64);
    EXPECT_EQ(read_pictures(proof, pyramid_order(1200), false), PicturesBeforeRange::Verdict::proved);
    EXPECT_EQ(proof.origin(), 42);
}

TEST(PicturesBeforeRange, RefusesAMissingSecondOrOffGridPictureBeforeTheRange) {
    std::vector<long long> missing = pyramid_order(1200);
    std::erase(missing, 500);
    PicturesBeforeRange without(1000, milliseconds, film, 64);
    EXPECT_EQ(read_pictures(without, missing, true), PicturesBeforeRange::Verdict::refuted);

    std::vector<long long> twice = pyramid_order(1200);
    twice.insert(twice.begin() + 600, 500);
    PicturesBeforeRange doubled(1000, milliseconds, film, 64);
    EXPECT_EQ(read_pictures(doubled, twice, true), PicturesBeforeRange::Verdict::refuted);

    PicturesBeforeRange off_grid(1000, milliseconds, film, 64);
    read_pictures(off_grid, pyramid_order(300), false);
    EXPECT_EQ(off_grid.add(matroska_pts(300, 42) + 20, true), PicturesBeforeRange::Verdict::refuted);
}

// A jump in the timestamps right after the range's first picture is the range's own (paired by order, as from
// the start), but the pictures read next could still be shown before it: a second picture of a number is refused.
TEST(PicturesBeforeRange, ReadsOnPastAJumpAfterTheRangesFirstPicture) {
    std::vector<long long> numbers = pyramid_order(1001);
    for (long long number = 5000; number < 5070; ++number) {
        numbers.push_back(number);
    }
    PicturesBeforeRange jumping(1000, milliseconds, film, 64);
    EXPECT_EQ(read_pictures(jumping, numbers, false), PicturesBeforeRange::Verdict::proved);

    numbers.insert(numbers.end() - 60, 998);
    PicturesBeforeRange doubled(1000, milliseconds, film, 64);
    EXPECT_EQ(read_pictures(doubled, numbers, false), PicturesBeforeRange::Verdict::refuted);
}

// A range near the file's end is proved by the end; a hidden packet (decoded, never shown) is not numbered.
TEST(PicturesBeforeRange, TheFilesEndProvesAndHiddenPacketsAreNotNumbered) {
    PicturesBeforeRange proof(1000, milliseconds, film, 64);
    read_pictures(proof, pyramid_order(497), false);
    EXPECT_EQ(proof.add(7, false), PicturesBeforeRange::Verdict::reading);
    std::vector<long long> rest = pyramid_order(1003);
    rest.erase(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(pyramid_order(497).size()));
    EXPECT_EQ(read_pictures(proof, rest, true), PicturesBeforeRange::Verdict::proved);
}

// A seek proved by another of the run's processes (note_range_proofs) is used without reading the file again (here
// the FFmpeg named does not exist), up to the picture it was proved to; a range further in is proved anew.
TEST(RangeSeek, UsesAHandedOverProofUpToThePictureItReached) {
    const std::filesystem::path file =
        std::filesystem::temp_directory_path() / ("vml_range_proof_" + std::to_string(std::random_device{}()) + ".mkv");
    std::ofstream(file) << "a stand-in for a video";
    VideoInfo info;
    info.path = file;
    info.codec_name = "HEVC";
    info.fps = 24000.0 / 1001;
    std::error_code ignored;
    const RangeProofFile as_read{file, std::filesystem::file_size(file, ignored),
                                 static_cast<long long>(
                                     std::filesystem::last_write_time(file, ignored).time_since_epoch().count()),
                                 "hevc",
                                 film};
    RangeProofs made;
    made.grids.push_back({as_read, false, 20000, std::pair(42LL, milliseconds)});
    made.landings.push_back({as_read, 14400, std::nullopt, 0, 600.5, 14395});
    note_range_proofs(made);

    const CancelToken cancel;
    DecodePlan plan;
    plan.codec = "hevc";
    plan_range_seek(plan, info, 14400, "no-such-ffmpeg", "no-such-ffprobe", cancel);
    ASSERT_TRUE(plan.seek.has_value());
    EXPECT_EQ(plan.seek->first_pts, 42);
    EXPECT_EQ(plan.seek->start, 600.5);  // where the proof's seek landed
    EXPECT_EQ(plan.seek->landed, 14395);

    plan.seek.reset();
    plan_range_seek(plan, info, 21600, "no-such-ffmpeg", "no-such-ffprobe", cancel);  // past the proof
    EXPECT_FALSE(plan.seek.has_value());
    std::filesystem::remove(file);
}

// One landing proof answers every grain setting: H.274 grain added when scored needs the keyframe the seek lands on
// to bring a grain message of its own (its grain would carry over from earlier pictures otherwise); without grain
// added, or with AV1's own, any landing does.
TEST(RangeSeek, GrainScoredNeedsAGrainMessageWhereTheSeekLands) {
    const std::filesystem::path file =
        std::filesystem::temp_directory_path() / ("vml_range_grain_" + std::to_string(std::random_device{}()) + ".mkv");
    std::ofstream(file) << "a stand-in for a video";
    VideoInfo info;
    info.path = file;
    info.codec_name = "VVC";
    info.fps = 24000.0 / 1001;
    std::error_code ignored;
    const RangeProofFile as_read{file, std::filesystem::file_size(file, ignored),
                                 static_cast<long long>(
                                     std::filesystem::last_write_time(file, ignored).time_since_epoch().count()),
                                 "vvc",
                                 film};
    RangeProofs made;
    made.grids.push_back({as_read, false, 20000, std::pair(0LL, milliseconds)});
    made.landings.push_back({as_read, 14400, std::nullopt, film_grain_h274});  // a keyframe with its own message
    made.landings.push_back({as_read, 19200, std::nullopt, 0});                // one without
    note_range_proofs(made);

    const CancelToken cancel;
    const auto seeks = [&](long long decode_start, int film_grain, unsigned kinds) {
        DecodePlan plan;
        plan.codec = "vvc";
        plan.film_grain = film_grain;
        plan.film_grain_kinds = kinds;
        plan_range_seek(plan, info, decode_start, "no-such-ffmpeg", "no-such-ffprobe", cancel);
        return plan.seek.has_value();
    };
    EXPECT_TRUE(seeks(14400, 1, film_grain_h274));
    EXPECT_FALSE(seeks(19200, 1, film_grain_h274));
    EXPECT_TRUE(seeks(19200, 0, film_grain_h274));  // scored without the grain
    EXPECT_TRUE(seeks(19200, 1, film_grain_av1));
    std::filesystem::remove(file);
}

}  // namespace vml
