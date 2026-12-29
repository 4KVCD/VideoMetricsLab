#include "vml/range_seek.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>

#include "isolated_parts.h"
#include "range_seek_parts.h"
#include "test_scopes.h"
#include "vml/film_grain_detect.h"
#include "vml/frame_range.h"
#include "vml/range_seek_proof.h"

namespace vml {

namespace {

constexpr Rational milliseconds{1, 1000};
constexpr Rational film{24000, 1001};

// A Matroska file's rounded timestamp of picture `number`, at the film rate.
long long matroska_pts(long long number, long long first) {
    return first + (number * 1001 + 12) / 24;
}

TEST(RangeSeek, LandingNeedsAnIndependentBasePictureNoLaterThanTheRange) {
    using frames_parts::accepts_landing;
    EXPECT_TRUE(accepts_landing("prores", {1}, 0, 100));
    EXPECT_TRUE(accepts_landing("dnxhd", {1}, 100, 100));
    EXPECT_FALSE(accepts_landing("prores", {1}, -1, 100));  // off grid
    EXPECT_FALSE(accepts_landing("dnxhd", {1}, 101, 100));
    EXPECT_FALSE(accepts_landing("unknown", {1}, 0, 100));

    // Enhancement-layer slices do not decide whether decoding can start.
    EXPECT_TRUE(accepts_landing("hevc", {0, 0, 1, 2, 9, 0x80, 0, 0, 1, 42, 1, 0x80}, 99, 100));  // CRA
    EXPECT_FALSE(accepts_landing("hevc", {0, 0, 1, 42, 9, 0x80, 0, 0, 1, 2, 1, 0x80}, 99, 100));
    EXPECT_TRUE(accepts_landing("hevc", {0, 0, 1, 32, 1, 0x80}, 99, 100));   // BLA
    EXPECT_FALSE(accepts_landing("hevc", {0, 0, 1, 44, 1, 0x80}, 99, 100));  // reserved
    EXPECT_TRUE(accepts_landing("vvc", {0, 0, 1, 0, 57, 0x80}, 99, 100));    // IDR
    EXPECT_TRUE(accepts_landing("vvc", {0, 0, 1, 1, 1, 0x80, 0, 0, 1, 0, 73, 0x80}, 99, 100));  // CRA
    EXPECT_FALSE(accepts_landing("vvc", {0, 0, 1, 0, 81, 0x80}, 99, 100));   // GDR
}

TEST(RangeSeek, AFilmFitsItsRoundedMatroskaGrid) {
    for (const long long number : {0LL, 1LL, 24LL, 14400LL, 151918LL}) {
        EXPECT_EQ(picture_number_at(matroska_pts(number, 42), 42, milliseconds, film), number);
    }
    EXPECT_EQ(picture_number_at(42 + 20, 42, milliseconds, film), -1);  // half a picture on
    EXPECT_EQ(picture_number_at(0, 42, milliseconds, film), -1);        // before the first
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
    EXPECT_TRUE(seek_is_worthwhile(720, film));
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
    const std::vector<std::string> own{"-export_side_data", "film_grain"};
    EXPECT_EQ(with_seek(own, std::nullopt), own);
    const std::vector<std::string> seeking{"-export_side_data", "film_grain", "-copyts", "-noaccurate_seek",
                                           "-ss",               "598.000000000"};
    EXPECT_EQ(with_seek(own, seek), seeking);
}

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

using Verdict = PicturesBeforeRange::Verdict;

Verdict read(PicturesBeforeRange& proof, const std::vector<long long>& numbers) {
    auto verdict = Verdict::reading;
    for (const long long number : numbers) {
        verdict = proof.add(matroska_pts(number, 42), true);
    }
    return verdict;
}

TEST(PicturesBeforeRange, OnlyOneOfEachPictureThroughTheStartMayBeShown) {
    const auto verdict = [](const std::vector<long long>& pictures) {
        PicturesBeforeRange proof(1000, milliseconds, film, 64);
        return read(proof, pictures);
    };
    auto numbers = pyramid_order(1200);
    EXPECT_EQ(verdict(numbers), Verdict::proved);
    numbers.insert(numbers.begin() + 600, 500);
    EXPECT_EQ(verdict(numbers), Verdict::refuted) << "duplicate";
    std::erase(numbers, 500);
    EXPECT_EQ(verdict(numbers), Verdict::refuted) << "missing";

    PicturesBeforeRange proof(1000, milliseconds, film, 64);
    EXPECT_EQ(read(proof, pyramid_order(300)), Verdict::reading);
    EXPECT_EQ(proof.add(matroska_pts(300, 42) + 20, true), Verdict::refuted) << "off grid";
}

TEST(PicturesBeforeRange, AJumpAfterTheStartCanStillHideALateDuplicate) {
    auto numbers = pyramid_order(1001);
    for (int number = 5000; number < 5070; ++number) {
        numbers.push_back(number);
    }
    PicturesBeforeRange jumping(1000, milliseconds, film, 64);
    EXPECT_EQ(read(jumping, numbers), Verdict::proved);
    numbers.insert(numbers.end() - 60, 998);
    PicturesBeforeRange doubled(1000, milliseconds, film, 64);
    EXPECT_EQ(read(doubled, numbers), Verdict::refuted);
}

TEST(PicturesBeforeRange, EofProvesOnlyACompletePrefixAndIgnoresHiddenPackets) {
    for (const int count : {1000, 1001, 1003}) {
        SCOPED_TRACE(count);
        PicturesBeforeRange proof(1000, milliseconds, film, 64);
        EXPECT_EQ(proof.add(7, false), Verdict::reading);
        EXPECT_EQ(read(proof, pyramid_order(count)), Verdict::reading);
        EXPECT_EQ(proof.origin(), 42);
        EXPECT_EQ(proof.end(), count > 1000 ? Verdict::proved : Verdict::refuted);
    }
}

TEST(RangeSeek, EachVideoSeeksToItsOwnDecodeStart) {
    const test::DecodingTrusted trusted;
    const test::ScopedVariable enabled("VML_RANGE_SEEK", "1");
    const test::Folder folder;
    const std::string absent = platform::path_text(folder / "absent");
    VideoInfo source;
    source.path = folder.write("source.mkv");
    source.codec_name = "hevc";
    source.fps = 24000.0 / 1001;
    VideoInfo distorted = source;
    distorted.path = folder.write("test.mkv");
    const RangeProofFile ref{source.path, platform::file_stamp(source.path).value(), "hevc", film};
    const RangeProofFile enc{distorted.path, platform::file_stamp(distorted.path).value(), "hevc", film};
    RangeProofs proofs;
    proofs.grids = {{ref, false, 14424, std::pair(42LL, milliseconds)},
                    {enc, false, 14472, std::pair(91LL, milliseconds)}};
    proofs.landings = {{ref, 14400, std::nullopt, 0, 600.5, 14395},
                       {enc, 14448, std::nullopt, 0, 602.5, 14440},
                       {enc, 14400, "no clean keyframe", 0, 0, 0}};
    // A damaged last landing must not leave either video's earlier answers in the child.
    const auto wire = isolated_parts::range_proofs_json(proofs);
    auto damaged = wire;
    damaged.at("landings").back().erase("landed");
    isolated_parts::take_range_proofs(damaged);
    const auto partial = range_proofs_of({source.path, distorted.path});
    EXPECT_TRUE(partial.grids.empty());
    EXPECT_TRUE(partial.landings.empty());
    isolated_parts::apply_parent_notes({{"range_proofs", wire}});

    // Score from 14424 with 24 pictures of context and 48 extra pictures before the test video.
    FrameRange range{14424, std::nullopt, 14400, std::nullopt, {0, 48}};
    std::vector<DecodePlan> plans(2);
    plans[0].codec = plans[1].codec = "hevc";
    plan_pair_seek(plans, distorted, source, range, absent, absent, CancelToken());
    const RangeSeek source_seek{600.5, 42, milliseconds, film, 14395};
    EXPECT_EQ(plans[0].seek, (RangeSeek{602.5, 91, milliseconds, film, 14440}));
    EXPECT_EQ(plans[1].seek, source_seek);

    range.leads = {};
    plan_pair_seek(plans, distorted, source, range, absent, absent, CancelToken());
    EXPECT_FALSE(plans[0].seek);
    EXPECT_EQ(plans[1].seek, source_seek);

    const RangeProofs exported = range_proofs_of({source.path});
    ASSERT_EQ(exported.grids.size(), 1u);
    ASSERT_EQ(exported.landings.size(), 1u);
    EXPECT_EQ(exported.grids.front().file.path, source.path);
    EXPECT_EQ(exported.landings.front().file.path, source.path);
    EXPECT_EQ(exported.landings.front().decode_start, 14400);
}

TEST(RangeSeek, InheritedGridEndsAtItsLastProvedFrameEvenWithALaterLanding) {
    const test::DecodingTrusted trusted;
    const test::Folder folder;
    for (const std::string codec : {"hevc", "vvc"}) {
        SCOPED_TRACE(codec);
        VideoInfo info;
        info.path = folder.write(codec + ".mkv", "video");
        info.codec_name = codec == "hevc" ? "HEVC" : "VVC";
        info.fps = 24000.0 / 1001;
        const RangeProofFile file{info.path, platform::file_stamp(info.path).value(), codec, film};
        RangeProofs proofs;
        proofs.grids.push_back({file, false, 19200, std::pair(42LL, milliseconds)});
        proofs.landings = {{file, 14400, std::nullopt, film_grain_h274, 600.5, 14395},
                           {file, 19200, std::nullopt, 0, 800.5, 19195},
                           {file, 19201, std::nullopt, 0, 800.5, 19195}};
        note_range_proofs(proofs);

        DecodePlan plan;
        plan.codec = codec;
        const auto seek = [&](long long start, unsigned grain = 0, bool apply = false) {
            plan.film_grain = apply ? 1 : 0;
            plan.film_grain_kinds = grain;
            plan_range_seek(plan, info, start, "no-such-ffmpeg", "no-such-ffprobe", CancelToken());
            return plan.seek;
        };
        EXPECT_EQ(seek(14400), (RangeSeek{600.5, 42, milliseconds, film, 14395}));
        EXPECT_EQ(seek(19200), (RangeSeek{800.5, 42, milliseconds, film, 19195}));
        EXPECT_FALSE(seek(19201));  // replaces the previous successful plan
        if (codec == "vvc") {
            EXPECT_TRUE(seek(14400, film_grain_h274, true));
            EXPECT_FALSE(seek(14400, film_grain_h274 | film_grain_afgs1, true));
            EXPECT_FALSE(seek(19200, film_grain_h274, true));
            EXPECT_TRUE(seek(19200, film_grain_h274));
            EXPECT_TRUE(seek(19200, film_grain_av1, true));
        }
    }
}

}  // namespace
}  // namespace vml
