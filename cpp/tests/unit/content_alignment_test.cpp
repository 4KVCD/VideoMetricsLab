// Lining two videos up by content (content_alignment.h, pair_alignment.h),
// on made-up fingerprints: a "film" of moving noise with a cut every second,
// read through a fake reader, so that no test decodes a video.
#include "vml/content_alignment.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "aligner.h"
#include "alignment_matching.h"
#include "keyframe_places.h"
#include "sample_search.h"
#include "small_reads.h"
#include "test_scopes.h"
#include "vml/geometry.h"
#include "vml/pair_alignment.h"

namespace vml {
namespace {

constexpr double fps = 10.0;

// A frame of the made-up film: noise of its scene (a cut every 10 frames),
// moving a sample to the right each frame; black, or a still, where asked.
enum class Kind { film, black, still };

std::uint8_t sample(long long scene, int x, int y) {
    std::uint64_t h = static_cast<std::uint64_t>(scene) * 0x9E3779B97F4A7C15ULL ^
                      (static_cast<std::uint64_t>(x) * 0xC2B2AE3D27D4EB4FULL) ^
                      (static_cast<std::uint64_t>(y) * 0x165667B19E3779F9ULL);
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 32;
    return static_cast<std::uint8_t>(h & 0xFF);
}

void add_frame(std::vector<std::uint8_t>& luma, Kind kind, long long picture, int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (kind == Kind::black) {
                luma.push_back(16);
            } else if (kind == Kind::still) {
                luma.push_back(sample(-1, x * 16 / width, y * 9 / height));
            } else {
                // The noise in 16x9 cells of the picture, so that a picture of another size shows the same.
                const long long scene = picture / 10;
                const int shift = static_cast<int>(picture % 10);
                luma.push_back(sample(scene, (x * 16 / width + shift) % 64, y * 9 / height));
            }
        }
    }
}

// A video: for each of its frames, which picture of the film it shows (-1 black, -2 a still).
using Video = std::vector<long long>;

Video film(long long first, long long count) {
    Video video;
    for (long long i = 0; i < count; ++i) {
        video.push_back(first + i);
    }
    return video;
}

Video with(Video video, const Video& more) {
    video.insert(video.end(), more.begin(), more.end());
    return video;
}

Video repeat(long long picture, long long count) { return Video(static_cast<std::size_t>(count), picture); }

Fingerprints read(const Video& video, long long first, long long max_frames, int width, int height,
                  const std::function<bool(const Fingerprints&)>& enough) {
    Fingerprints prints;
    prints.width = width;
    prints.height = height;
    prints.first = first;
    long long n = first;
    for (; n < static_cast<long long>(video.size()) && prints.count() < max_frames; ++n) {
        const long long picture = video[static_cast<std::size_t>(n)];
        add_frame(prints.luma, picture == -1 ? Kind::black : picture == -2 ? Kind::still : Kind::film, picture, width,
                  height);
        if (enough && enough(prints)) {
            return prints;
        }
    }
    prints.reached_end = prints.count() < max_frames;
    return prints;
}

AlignmentOptions small_options() {
    AlignmentOptions options;
    options.window_seconds = 4;
    options.max_offset_seconds = 2;
    options.skip_seconds = 3;
    options.fingerprint_width = 16;
    options.fingerprint_height = 9;
    options.confirm_frames = 8;
    return options;
}

// What a test does to the pictures of a read of `video` from its frame `first` on.
using Change = std::function<void(AlignSide side, const Video& video, long long first, Fingerprints& prints)>;

// Reads the two videos, which must outlive it, with `change` done to each read.
FingerprintReader reader_of(const Video& reference, const Video& test, const Change& change = {}) {
    return [&reference, &test, change](AlignSide side, long long first, long long max_frames, int width, int height,
                                       const std::function<bool(const Fingerprints&)>& enough,
                                       const std::function<void(double)>& read_progress) {
        if (read_progress) {
            read_progress(0.5);
        }
        const Video& video = side == AlignSide::reference ? reference : test;
        Fingerprints prints = read(video, first, max_frames, width, height, enough);
        if (change) {
            change(side, video, first, prints);
        }
        return prints;
    };
}

Alignment align(const Video& reference, const Video& test, const AlignmentOptions& options = small_options(),
                const std::function<void(double)>& progress = {}, const Change& change = {}, long long center = 0) {
    return align_with(read_each(reader_of(reference, test, change)), fps, static_cast<long long>(reference.size()),
                      static_cast<long long>(test.size()), 32, 18, options, CancelToken(), {}, progress, center);
}

VideoInfo video_of(double seconds, long long frames = 0) {
    VideoInfo info;
    info.path = "Y:/vml-test/clips/video.mkv";
    info.format_name = "matroska,webm";
    info.codec_name = "h264";
    info.width = 640;
    info.height = 360;
    info.fps = info.nominal_fps = info.average_fps = fps;
    info.duration = seconds;
    info.nb_frames = frames;
    return info;
}

// A video's keyframes, one in every `apart` frames, and all of its pictures, as the search reads them.
alignment_parts::KeyframePrints keyframes_of(const Video& video, std::size_t apart) {
    alignment_parts::KeyframePrints keyframes;
    for (std::size_t frame = 0; frame < video.size(); frame += apart) {
        keyframes.at.push_back(static_cast<double>(frame) / fps);
        const Fingerprints one = read(video, static_cast<long long>(frame), 1, alignment_parts::keyframe_print_width,
                                      alignment_parts::keyframe_print_height, nullptr);
        keyframes.luma.insert(keyframes.luma.end(), one.luma.begin(), one.luma.end());
    }
    return keyframes;
}

alignment_parts::KeyframePlaces places_of(const Video& clip, const Video& reference, std::size_t apart) {
    return {read(clip, 0, static_cast<long long>(clip.size()), alignment_parts::keyframe_print_width,
                 alignment_parts::keyframe_print_height, nullptr),
            keyframes_of(reference, apart), static_cast<long long>(reference.size()), fps};
}

// Where a clip may be in a film, by the film's keyframes: its place to half a second, and every other ruled out; each of two where a
// scene comes twice; none where it isn't in the film. A place between keyframes too far apart, and black against
// black, is left open, not ruled out, and the times of the keyframes that would tell are asked for.
TEST(ContentAlignment, AFilmsKeyframesTellWhereAClipMayBe) {
    const auto within_half_a_second = [](long long found, long long place) {
        return 2 * std::llabs(found - place) <= std::llround(fps);
    };
    const Video reference = with(with(film(0, 600), film(300, 100)), film(700, 300));
    const auto at_700 = places_of(film(700, 120), reference, 30);
    ASSERT_EQ(at_700.best(29.0).size(), 1U);
    EXPECT_TRUE(within_half_a_second(at_700.best(29.0).front(), 700));
    EXPECT_FALSE(at_700.any_open());

    std::vector<long long> twice = places_of(film(300, 90), reference, 30).best(29.0);
    std::ranges::sort(twice);
    ASSERT_EQ(twice.size(), 2U);
    EXPECT_TRUE(within_half_a_second(twice[0], 300));
    EXPECT_TRUE(within_half_a_second(twice[1], 600));

    const auto elsewhere = places_of(film(5000, 120), reference, 30);
    EXPECT_TRUE(elsewhere.best(29.0).empty());
    EXPECT_FALSE(elsewhere.any_open());

    const auto too_few = places_of(film(5000, 120), reference, 200);
    EXPECT_TRUE(too_few.best(29.0).empty());
    EXPECT_TRUE(too_few.any_open());
    EXPECT_FALSE(too_few.would_tell().empty());

    const auto black = places_of(repeat(-1, 120), with(film(0, 300), repeat(-1, 400)), 30);
    EXPECT_TRUE(black.best(29.0).empty());
    EXPECT_TRUE(black.any_open());
}

// A clip looked for in all of a film (align_sample), its keyframes' places and the proofs made up: a place proven is the
// answer, two are named and neither scored, and "not found" is said only where every place is ruled out; else why not.
TEST(ContentAlignment, ASearchOfTheWholeReferenceSaysWhatItFoundOrWhyItIsNotSure) {
    const auto at = [](Alignment::Outcome outcome, long long offset) {
        Alignment look;
        look.fps = fps;
        look.outcome = outcome;
        look.offset = offset;
        look.test_frames = 200;
        return look;
    };
    const Alignment nothing = at(Alignment::Outcome::no_match, 0);
    // As like the film at two offsets, `apart` frames from each other
    const auto twice = [&](long long offset, long long apart) {
        Alignment look = at(Alignment::Outcome::uncertain, offset);
        WindowMatch match;
        match.verdict = WindowMatch::Verdict::ambiguous;
        match.offset = offset;
        match.runner_up_offset = offset - apart;
        match.score = match.runner_up = 0.99;
        look.windows = {match};
        return look;
    };
    using NotRuledOut = Alignment::NotRuledOut;
    struct Case {
        const char* what;
        SamplePlaces places;
        std::vector<Alignment> proofs;  // of each place, then near the start
        double test_seconds;
        Alignment::Outcome outcome;
        NotRuledOut why = NotRuledOut::no;
        std::vector<long long> found_at{};
    };
    using enum Alignment::Outcome;
    const std::vector<Case> cases = {
        {"found at its second place", {{-900, -5000}, true}, {nothing, at(offset, -5000)}, 20, offset},
        {"a scene twice", {{-900, -5000}, true}, {at(offset, -900), at(offset, -5000)}, 20, uncertain,
         NotRuledOut::no, {900, 5000}},
        {"a loop of 15 s", {{-900}, true}, {twice(-900, 150)}, 20, uncertain, NotRuledOut::no, {900, 1050}},
        {"a still scene, 3 frames", {{-900}, true}, {twice(-900, 3), nothing}, 20, uncertain},
        {"nowhere", {{}, true}, {nothing}, 20, no_match},
        {"nowhere, too short", {{}, false}, {nothing}, 20, uncertain, NotRuledOut::too_short},
        {"nowhere, places left open", {{}, false}, {nothing}, 60, uncertain, NotRuledOut::other},
        {"no index", {{}, false, true}, {nothing}, 20, uncertain, NotRuledOut::no_index},
    };
    for (const Case& one : cases) {
        SCOPED_TRACE(one.what);
        PairAlignmentRequest request;
        request.reference = video_of(3600);
        request.test = video_of(one.test_seconds);
        std::size_t proofs = 0;
        const Alignment found = align_sample(
            request, [&](const FrameSpan&, const std::function<void(double)>&) { return one.places; },
            [&](long long, const std::function<void(double)>&) { return one.proofs.at(proofs++); }, {}, {});
        EXPECT_EQ(proofs, one.proofs.size());
        EXPECT_EQ(found.outcome, one.outcome);
        EXPECT_EQ(found.not_ruled_out, one.why);
        EXPECT_EQ(found.found_at, one.found_at);
        const std::optional<Alignment> back = alignment_from_json(alignment_json(found));
        ASSERT_TRUE(back);
        EXPECT_EQ(back->not_ruled_out, one.why);
    }
}

// A sample cut from far into the reference (a 30 s clip from minute 8, say): the look near the start can't
// reach it; the look around its place, roughly known, finds the frame and scores the sample. With its lead
// given by hand instead, the frames both have after it are scored.
TEST(ContentAlignment, ASampleFromFarIntoTheReferenceIsFoundAndScored) {
    const Video reference = film(0, 3000);
    const Video test = film(1800, 300);
    EXPECT_NE(align(reference, test).outcome, Alignment::Outcome::offset);  // offsets up to 2 s: not reached
    EXPECT_TRUE(may_be_a_sample(fps, 3000, 300, small_options()));
    EXPECT_FALSE(may_be_a_sample(fps, 400, 390, small_options()));
    const FingerprintReader reader = reader_of(reference, test);
    const Alignment found = align_with(read_each(reader), fps, 3000, 300, 32, 18, small_options(), CancelToken(), {},
                                       {}, -1800 + 7);  // roughly there, as a keyframe or a lead typed as a time says
    EXPECT_EQ(found.outcome, Alignment::Outcome::offset) << alignment_message(found);
    EXPECT_EQ(found.offset, -1800);
    EXPECT_EQ(found.common_frames, 300);
    EXPECT_TRUE(part_of_reference(found));
    EXPECT_EQ(alignment_message(found),
              "A part of the reference, from its 0:03:00.000 (frame 1800): that part is scored: 0:00:30.000.");

    const std::optional<ComparedRange> by_hand = lead_common_range(video_of(300.0), video_of(30.0), ComparedRange{},
                                                                   Leads{1800, 0});
    ASSERT_TRUE(by_hand);
    EXPECT_EQ(by_hand->start, 1800);
    EXPECT_EQ(by_hand->end, 2100);
    EXPECT_TRUE(by_hand->in_frames());
    EXPECT_FALSE(lead_common_range(video_of(300.0), video_of(30.0), ComparedRange{}, {}));  // no lead
    const ComparedRange given{1800, 2000, RangeUnit::frames};
    EXPECT_FALSE(lead_common_range(video_of(300.0), video_of(30.0), given, Leads{1800, 0}));
    EXPECT_FALSE(lead_common_range(video_of(300.0), video_of(120.0), ComparedRange{}, Leads{1800, 0}));  // as long
}

TEST(ContentAlignment, ALongerReferenceIsAlignedAtZeroAndItsCommonLengthScored) {
    // The KI-28 pair's shape: the same frames, the reference a second longer at the end.
    std::vector<double> told;
    const Alignment alignment = align(film(0, 400), film(0, 390), small_options(), [&told](double share) {
        told.push_back(share);
    });
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, 0);
    EXPECT_EQ(alignment.common_frames, 390);
    EXPECT_TRUE(alignment.test_counted);
    ASSERT_EQ(alignment.checks.size(), 2U);
    EXPECT_TRUE(alignment.checks[0].passed);
    EXPECT_EQ(alignment_message(alignment),
              "Lines up with the reference from the start; the reference goes on 1.0 s longer. The common length is "
              "scored: 0:00:39.000.");
    // The progress only goes forward, and ends at the end.
    ASSERT_FALSE(told.empty());
    EXPECT_TRUE(std::is_sorted(told.begin(), told.end()));
    EXPECT_EQ(told.back(), 1.0);
    // The range that scores it: frames [0, 390), within the shorter video's length.
    const std::optional<ComparedRange> range = common_length_range(alignment, video_of(40.0), video_of(39.0));
    ASSERT_TRUE(range);
    EXPECT_EQ(range->start, 0);
    EXPECT_EQ(range->end, 390);
    EXPECT_TRUE(range->in_frames());
    // A length that holds fewer frames than were counted: the range stays within it, as pair_problem asks.
    EXPECT_EQ(common_length_range(alignment, video_of(40.0), video_of(38.9))->end, 389);
}

TEST(ContentAlignment, FramesAddedOrCutAtTheStartAreAnOffsetScoredWithALead) {
    // The test with 7 frames of black first: offset +7 (the test's frame 7 is the reference's 0), scored with
    // the test's first 7 frames passed over, over the 400 frames both have after it.
    const Alignment delayed = align(film(0, 400), with(repeat(-1, 7), film(0, 400)));
    EXPECT_EQ(delayed.outcome, Alignment::Outcome::offset) << alignment_message(delayed);
    EXPECT_EQ(delayed.offset, 7);
    EXPECT_EQ(delayed.common_frames, 400);
    EXPECT_FALSE(common_length_range(delayed, video_of(40.0), video_of(40.7)));  // not from the start
    EXPECT_EQ(alignment_leads(delayed), (Leads{0, 7}));
    EXPECT_EQ(aligned_range(delayed, video_of(40.0), video_of(40.7)), (ComparedRange{0, 400, RangeUnit::frames}));
    EXPECT_EQ(alignment_message(delayed),
              "Starts 0.700 s later than the reference: its first frames are passed over, and the rest lines up. "
              "The common length is scored: 0:00:40.000.");
    // The test cut 12 frames into the reference's start: offset -12, the reference's first 12 passed over.
    const Alignment trimmed = align(film(0, 400), film(12, 388));
    EXPECT_EQ(trimmed.outcome, Alignment::Outcome::offset) << alignment_message(trimmed);
    EXPECT_EQ(trimmed.offset, -12);
    EXPECT_EQ(alignment_leads(trimmed), (Leads{12, 0}));
    // The reference's frames: from its lead, as many as both have.
    EXPECT_EQ(aligned_range(trimmed, video_of(40.0), video_of(38.8)), (ComparedRange{12, 400, RangeUnit::frames}));
    EXPECT_EQ(alignment_message(trimmed),
              "Starts 1.2 s earlier than the reference: the reference's first frames are passed over, and the rest "
              "lines up. The common length is scored: 0:00:38.800.");
    // A drift has no leads.
    Alignment drift = trimmed;
    drift.outcome = Alignment::Outcome::drift;
    EXPECT_FALSE(alignment_leads(drift));
    EXPECT_FALSE(aligned_range(drift, video_of(40.0), video_of(38.8)));
}

TEST(ContentAlignment, FramesDroppedPartwayAreADriftAndSayWhere) {
    // 5 frames missing from the test after its frame 200.
    const Alignment drift = align(film(0, 400), with(film(0, 200), film(205, 195)));
    EXPECT_EQ(drift.outcome, Alignment::Outcome::drift) << alignment_message(drift);
    EXPECT_EQ(drift.offset, 0);
    ASSERT_TRUE(drift.end_offset);
    EXPECT_EQ(*drift.end_offset, -5);
    ASSERT_TRUE(drift.drift_between);
    EXPECT_LE(drift.drift_between->first, 200);
    EXPECT_GE(drift.drift_between->second, 200);
    EXPECT_EQ(drift.common_frames, 0);
    EXPECT_FALSE(common_length_safe(drift));
    EXPECT_TRUE(alignment_message(drift).starts_with("Frames dropped in the test video between "))
        << alignment_message(drift);
}

TEST(ContentAlignment, BlackAndAStillAtTheStartAreLookedPast) {
    // Both videos open with 2 s of black and 1 s of a still, as a logo.
    const Video opening = with(repeat(-1, 20), repeat(-2, 10));
    const Alignment alignment = align(with(opening, film(0, 400)), with(opening, film(0, 390)));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    ASSERT_FALSE(alignment.windows.empty());
    EXPECT_GE(alignment.windows[0].test_first, 30);  // the start window begins past them
}

TEST(ContentAlignment, AnotherFilmIsNoMatchAfterTryingTheMiddleToo) {
    const Alignment alignment = align(film(0, 400), film(100000, 380));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::no_match) << alignment_message(alignment);
    EXPECT_EQ(alignment.common_frames, 0);
    // Both ends found nothing, and the windows by share were tried all the same.
    EXPECT_EQ(std::ranges::count_if(alignment.windows,
                                    [](const WindowMatch& match) { return !match.place.ends_with("(middle)"); }),
              6);
    EXPECT_EQ(alignment_message(alignment),
              "Couldn't line these up: the test video's pictures are not found in the reference. Not scored.");
}

TEST(ContentAlignment, AnOffsetBeyondBothEndsIsFoundInTheMiddle) {
    // Unclear ends on both sides (a loop at the start, black at the end) and an offset of +12: the start and
    // end say nothing, the windows by share do, and the offset is still not scored.
    Video loop;
    for (int i = 0; i < 8; ++i) {
        loop = with(loop, film(5000, 5));
    }
    const Video reference = with(with(loop, film(0, 400)), repeat(-1, 40));
    const Video test = with(with(repeat(-1, 12), with(loop, film(0, 400))), repeat(-1, 20));
    const Alignment alignment = align(reference, test);
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, 12);
    EXPECT_GT(alignment.windows.size(), 2U);
}

TEST(ContentAlignment, AnUnclearEndTriesWindowsBySharesOfTheRunningTime) {
    // Both videos end on a loop of five moving frames (as credits that look alike at many offsets): the
    // end window and the one at 90 % of the running time are in it and say nothing sure; 75 % is in
    // the film and does. (A still end card is looked past instead, as black is.)
    Video loop;
    for (int i = 0; i < 14; ++i) {
        loop = with(loop, film(5000, 5));
    }
    const Video reference = with(film(0, 400), loop);
    const Video test = with(film(0, 400), Video(loop.begin(), loop.end() - 10));
    const Alignment alignment = align(reference, test);
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    ASSERT_GE(alignment.windows.size(), 4U);  // then the middle ones
    EXPECT_EQ(alignment.windows[1].verdict, WindowMatch::Verdict::ambiguous);
    EXPECT_EQ(alignment.windows[2].place, "90%");
    EXPECT_NE(alignment.windows[2].verdict, WindowMatch::Verdict::trusted);
    EXPECT_EQ(alignment.windows[3].place, "75%");
    EXPECT_EQ(alignment.windows[3].verdict, WindowMatch::Verdict::trusted);
}

TEST(ContentAlignment, OneEndAtZeroAndTheOtherUnclearIsUncertainButSafeToScore) {
    // The test's second half is a loop that matches nowhere for sure: only the start (and 10 %, 25 %
    // in the film) match, at 0.
    Video loop;
    for (int i = 0; i < 60; ++i) {
        loop = with(loop, film(5000, 5));
    }
    const Alignment alignment =
        align(with(film(0, 100), loop), with(film(0, 100), Video(loop.begin(), loop.end() - 20)));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::uncertain) << alignment_message(alignment);
    EXPECT_TRUE(common_length_safe(alignment));
    EXPECT_GT(alignment.common_frames, 0);
    EXPECT_TRUE(common_length_range(alignment, video_of(40.0), video_of(38.0)));
    EXPECT_TRUE(alignment_message(alignment).starts_with("Not sure these line up: one end matched"));
    // Not safe once a check failed, or a window matched at another offset.
    Alignment failed = alignment;
    failed.checks.front().passed = false;
    EXPECT_FALSE(common_length_safe(failed));
    Alignment elsewhere = alignment;
    elsewhere.windows.back().verdict = WindowMatch::Verdict::trusted;
    elsewhere.windows.back().offset = 4;
    EXPECT_FALSE(common_length_safe(elsewhere));
    EXPECT_EQ(alignment_message(elsewhere),
              "Not sure how these line up: no offset was found at both ends. Not scored.");
}

TEST(ContentAlignment, AStillEndCardIsLookedPast) {
    const Alignment alignment = align(with(film(0, 400), repeat(-2, 60)), with(film(0, 400), repeat(-2, 50)));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    ASSERT_GE(alignment.windows.size(), 2U);
    EXPECT_EQ(alignment.windows[1].place, "end");
    EXPECT_LE(alignment.windows[1].test_end, 401);  // the cut into the still is motion: its first frame counts
}

TEST(ContentAlignment, AStillWindowIsNotTrustedAtAnyOffset) {
    Fingerprints still = read(repeat(-2, 200), 0, 200, 16, 9, nullptr);
    const WindowMatch match = match_window(still, 50, 90, still, -20, 20, small_options());
    EXPECT_NE(match.verdict, WindowMatch::Verdict::trusted);
}

// Which of a pair's alignment reads decode on the GPU (alignment_decoders):
// videos larger than 1280x720 (a Mac's: larger than 1920x1080 and deeper than
// 8 bits); both on its one decoder only where both are larger than 1920x1080,
// else the costlier one.
TEST(ContentAlignment, AlignmentReadsDecodeOnTheGpuByTheirSize) {
    VideoInfo large;
    large.codec_name = "hevc";
    large.pix_fmt = "yuv420p10le";
    large.width = 3840;
    large.height = 2160;
    VideoInfo full_hd = large;
    full_hd.width = 1920;
    full_hd.height = 1080;
    VideoInfo hd = large;
    hd.width = 1280;
    hd.height = 720;
    VideoInfo eight_bit = large;
    eight_bit.pix_fmt = "yuv420p";

    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv", "d3d11va"};
    const AlignmentDecoders both_large = alignment_decoders(pc, GpuVendor::nvidia, large, large);
    EXPECT_EQ(both_large.reference, "cuda");
    EXPECT_EQ(both_large.test, "cuda");
    const AlignmentDecoders one_large = alignment_decoders(pc, GpuVendor::nvidia, full_hd, large);
    EXPECT_EQ(one_large.reference, std::nullopt);  // the 4K video, more pixels, keeps the one decoder
    EXPECT_EQ(one_large.test, "cuda");
    VideoInfo busy = full_hd;
    busy.bit_rate = 19'000'000;
    VideoInfo light = full_hd;
    light.bit_rate = 2'000'000;
    const AlignmentDecoders same_size = alignment_decoders(pc, GpuVendor::nvidia, light, busy);
    EXPECT_EQ(same_size.reference, std::nullopt);
    EXPECT_EQ(same_size.test, "cuda");  // the higher bitrate
    EXPECT_EQ(alignment_decoders(pc, GpuVendor::nvidia, full_hd, full_hd).reference, "cuda");  // a tie: the reference
    EXPECT_EQ(alignment_decoders(pc, GpuVendor::nvidia, hd, hd).reference, std::nullopt);  // 720p: faster in software

    const AlignmentDecoders intel = alignment_decoders(pc, GpuVendor::intel, large, large);
    EXPECT_EQ(intel.reference, "qsv");
    EXPECT_EQ(intel.test, "qsv");

    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_codecs = {"h264", "hevc"};
    const AlignmentDecoders apple = alignment_decoders(mac, GpuVendor::automatic, large, eight_bit);
    EXPECT_EQ(apple.reference, "videotoolbox");
    EXPECT_EQ(apple.test, std::nullopt);  // 8-bit: in software, as on the libvmaf routes
    EXPECT_EQ(alignment_decoders(mac, GpuVendor::automatic, full_hd, full_hd).reference, std::nullopt);
}

// A video's small pictures made into prints (RunPrints): each value the mean of
// 4x4 samples at 8 bits, a limited range widened to the full one, whatever
// the depth; the pictures of two runs apart kept apart; a run the video ends
// in marked so.
TEST(ContentAlignment, PrintsAreTheMeansOfSmallPictures) {
    using namespace alignment_parts;
    const ReadSize size = read_size(2, 1);
    ASSERT_EQ(size.width, 8);
    ASSERT_EQ(size.height, 4);
    EXPECT_EQ(read_size(640, 268).box, 1);  // the PSNR checks' pictures: as they are
    // The left box 16 and 235 in turn, limited range's black and white; the right one all 126
    const auto picture = [](int depth) {
        std::vector<std::uint8_t> samples;
        for (int i = 0; i < 8 * 4; ++i) {
            const int level = (i % 8 < 4 ? (i % 2 == 0 ? 16 : 235) : 126) << (depth - 8);
            samples.push_back(static_cast<std::uint8_t>(level & 255));
            if (depth > 8) {
                samples.push_back(static_cast<std::uint8_t>(level >> 8));
            }
        }
        return samples;
    };
    const std::vector<FrameRun> runs{{5, 6}, {9, 12}};
    RunPrints prints(runs, size, {}, {});
    prints.add(picture(8), 8, true);
    ASSERT_TRUE(prints.wants());
    prints.add(picture(10), 10, true);
    ASSERT_TRUE(prints.wants());
    prints.add(picture(8), 8, false);
    EXPECT_EQ(prints.count(), 3);
    const std::vector<Fingerprints> got = prints.take(true);
    EXPECT_EQ(got[0].luma, (std::vector<std::uint8_t>{128, 128}));
    EXPECT_FALSE(got[0].reached_end);
    EXPECT_EQ(got[1].first, 9);
    EXPECT_EQ(got[1].luma, (std::vector<std::uint8_t>{128, 128, 126, 126}));
    EXPECT_TRUE(got[1].reached_end);
}

TEST(ContentAlignment, PsnrOfTheSamePicturesIsAHundred) {
    const Fingerprints prints = read(film(0, 50), 0, 50, 16, 9, nullptr);
    EXPECT_EQ(luma_psnr(prints, prints, 10, 10, 0).value_or(0), 100.0);
    EXPECT_LT(luma_psnr(prints, prints, 10, 10, 1).value_or(100), 20.0);
    EXPECT_FALSE(luma_psnr(prints, prints, 10, 10, 500));
}

TEST(ContentAlignment, OnlyPairsWhoseLengthsAloneDifferAreChecked) {
    const VideoInfo reference = video_of(40.0);
    EXPECT_TRUE(lengths_alone_differ(reference, video_of(39.0)));
    EXPECT_TRUE(needs_alignment_check(reference, video_of(39.0), ComparedRange{}, false));
    EXPECT_FALSE(lengths_alone_differ(reference, video_of(40.05)));  // the same length, as durations_match says
    VideoInfo other_rate = video_of(39.0);
    other_rate.fps = other_rate.nominal_fps = other_rate.average_fps = 25.0;
    EXPECT_FALSE(lengths_alone_differ(reference, other_rate));  // its rate is the answer, not an alignment
    VideoInfo unknown = video_of(0.0);
    EXPECT_FALSE(lengths_alone_differ(reference, unknown));
    // A range of the user's own, or a resolution test, is not checked.
    EXPECT_FALSE(needs_alignment_check(reference, video_of(39.0), ComparedRange{0, 20, RangeUnit::seconds}, false));
    EXPECT_FALSE(needs_alignment_check(reference, video_of(39.0), ComparedRange{}, true));
    EXPECT_EQ(alignment_check_note(reference, video_of(39.0)),
              "Its length (0:00:39.000) differs from the reference's (0:00:40.000): checking how they line up, by "
              "their content.");
}

TEST(ContentAlignment, TheSavedResultIsReadBackAsItWasAndFiledByEverythingThatChangesIt) {
    Alignment alignment = align(film(0, 400), with(film(0, 200), film(205, 195)));  // a drift: every field
    alignment.seconds = 0;  // the time it took is not kept
    const std::optional<Alignment> back = alignment_from_json(nlohmann::json::parse(alignment_json(alignment).dump()));
    ASSERT_TRUE(back);
    EXPECT_EQ(alignment_json(*back).dump(), alignment_json(alignment).dump());
    EXPECT_FALSE(alignment_from_json(nlohmann::json::object({{"outcome", "sideways"}})));

    const test::Folder folder;
    const std::filesystem::path& base = folder.path();
    const AlignmentOptions options;
    const std::string key = alignment_key("aaa", "bbb", CropChoice(), options);
    EXPECT_FALSE(load_saved_alignment(base, key));
    save_alignment(base, key, alignment);
    const std::optional<Alignment> saved = load_saved_alignment(base, key);
    ASSERT_TRUE(saved);
    EXPECT_EQ(saved->outcome, Alignment::Outcome::drift);
    EXPECT_EQ(saved->seconds, 0.0);
    // Damaged: none, not an error.
    for (const char* damaged : {R"({"format": "alignment-1", "alignment": 3)", R"({"format": 1, "alignment": {}})",
                                R"({"format": null, "alignment": {}})", R"({"alignment": {}})", "[]"}) {
        SCOPED_TRACE(damaged);
        std::ofstream(alignment_store_folder(base) / (key + ".json")) << damaged;
        EXPECT_FALSE(load_saved_alignment(base, key));
    }
    // A file that could not be read has no key: another such file's result is not its.
    save_alignment(base, "", alignment);
    EXPECT_FALSE(load_saved_alignment(base, ""));

    // The key is the hash of the two files, the black bars and every threshold (not whole_read_seconds, which is speed
    // only), so these two, with the defaults and with every one set to a value no other has, change where one is left
    // out, moved or written another way. New rules change them on purpose (alignment_rules_version).
    EXPECT_EQ(key, "e267bc12f115e584a6d86f57228ea9efffb2b7f48683cbcd9906de30bb133f1e");
    AlignmentOptions own;
    own.window_seconds = 21.5;
    own.max_offset_seconds = 22.5;
    own.skip_seconds = 23.5;
    own.fingerprint_width = 65;
    own.fingerprint_height = 37;
    own.start_probes = {0.11, 0.26};
    own.end_probes = {0.91, 0.76};
    own.interior_probes = {0.51};
    own.drift_probes = 7;
    own.confirm_frames = 49;
    own.confirm_width = 641;
    own.good = 0.86;
    own.margin = 0.12;
    own.promising = 0.46;
    own.far_frames = 4;
    own.detail = 6.5;
    own.motion = 0.65;
    own.confirm_psnr = 22.25;
    own.confirm_peak = 0.55;
    own.agreeing_windows = 5;
    own.agreeing_peak = 1.25;
    own.part_share = 0.13;
    own.frame_match = 0.71;
    own.frame_detail = 15.5;
    EXPECT_EQ(alignment_key("bbb", "ccc", CropChoice(CropMode::manual, {1, 2, 3, 4}, {5, 6, 7, 8}), own),
              "db8b0bddae8046e2fb4c94fac0554746a0b33777c2cefb2fca02671ce8d82f79");
}

// Found by an independent review (2026-12-01): each failed at 5ac29381.

// Finding: a read that starts past the reference's end hands back no frames with reached_end set, and
// align_with takes the read's first frame as the reference's length ("counted").
// #363's review: where the start's chain fails, the end's reads (FFmpeg
// reading the test's end and the middles, a long film's minutes) are ended,
// not waited for to their end. The end's read here holds until it is
// cancelled; the 10 s is only there so that a failure doesn't hang.
TEST(ContentAlignment, AStartThatFailsEndsTheEndsReadsRatherThanWaitingForThem) {
    std::mutex mutex;
    std::condition_variable changed;
    bool end_reading = false;
    bool end_cancelled = false;
    const FingerprintSpansReader reader = [&](AlignSide side, const std::vector<FrameSpan>& spans, int, int,
                                              const std::function<bool(const Fingerprints&)>&,
                                              const std::function<void(double)>&, const CancelToken& cancel) {
        std::unique_lock lock(mutex);
        if (side == AlignSide::test && spans.front().first == 0) {  // the start's: fails once the end reads
            EXPECT_TRUE(changed.wait_for(lock, std::chrono::seconds(30), [&] { return end_reading; }));
            throw std::runtime_error("the start can't be read");
        }
        end_reading = true;
        changed.notify_all();
        lock.unlock();
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!cancel.cancelled() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        lock.lock();
        end_cancelled = cancel.cancelled();
        cancel.throw_if_cancelled();
        return std::vector<Fingerprints>(spans.size());
    };
    AlignmentOptions options = small_options();
    options.whole_read_seconds = 0;  // the windows' own reads, which this is about
    EXPECT_THROW(align_with(reader, fps, 400, 390, 32, 18, options, CancelToken()), std::runtime_error);
    EXPECT_TRUE(end_cancelled);
}

// A short video, or the short stretch of a film that a clip is looked for in, is read once, and the windows are cut
// from that read: the alignment is the one its windows' own reads give, on every kind of pair.
TEST(ContentAlignment, WholeReadsGiveTheSameAlignmentAsTheWindowsOwnReads) {
    struct Pair {
        Video reference;
        Video test;
        long long center = 0;
    };
    const std::vector<Pair> pairs = {
        {film(0, 400), with(repeat(-1, 7), film(0, 400))},   // an offset, the test longer
        {film(0, 400), with(film(0, 200), film(205, 195))},  // a drift
        {film(0, 1000), film(600, 300), -593},               // a clip of a film, its place known roughly
    };
    for (const auto& [reference, test, center] : pairs) {
        std::array<int, 2> fingerprint_reads{};  // the reference's, the test's
        const auto count = [&](AlignSide side, const Video&, long long, const Fingerprints& prints) {
            if (prints.width == small_options().fingerprint_width) {
                ++fingerprint_reads[side == AlignSide::reference ? 0 : 1];
                EXPECT_LE(prints.count(), 410);  // the stretch, not the film
            }
        };
        const auto aligned = [&](double whole_read_seconds) {
            AlignmentOptions options = small_options();
            options.whole_read_seconds = whole_read_seconds;
            Alignment alignment = align(reference, test, options, {}, count, center);
            alignment.seconds = 0.0;
            return alignment_json(alignment).dump();
        };
        const std::string own_reads = aligned(0);
        fingerprint_reads = {};
        EXPECT_EQ(aligned(1000), own_reads);
        // Each video read once at the fingerprints' size.
        EXPECT_EQ(fingerprint_reads, (std::array<int, 2>{1, 1})) << own_reads;
    }
}

TEST(ContentAlignment, AReadPastTheReferencesEndIsNotItsLength) {
    const Alignment alignment = align(film(0, 100), film(0, 400));
    EXPECT_EQ(alignment.reference_frames, 100) << "counted=" << alignment.reference_counted;
    if (common_length_safe(alignment)) {
        EXPECT_LE(alignment.common_frames, 100);
    }
}

// Finding: stills held between cuts (a slideshow, a screen recording). Both ends are trusted at offset 0, but the
// confirming PSNR is taken where nothing moves, is no peak, and the pair is "uncertain" with a message that says
// no offset was found, and no way to score the common length.
TEST(ContentAlignment, StillsBetweenCutsLineUpOrAreAtLeastSafeToScore) {
    Video reference;
    for (long long i = 0; i < 400; ++i) {
        reference.push_back(i / 30 * 10);  // a new picture every 30 frames, still in between
    }
    const Video test(reference.begin(), reference.begin() + 390);
    const Alignment alignment = align(reference, test);
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_TRUE(common_length_safe(alignment));
}

// Finding: a frame dropped and another repeated later leaves both ends at offset 0: "aligned", though every
// frame between the two is paired with its neighbour.
TEST(ContentAlignment, AFrameDroppedAndOneRepeatedLaterIsNotAligned) {
    Video test = film(0, 100);                       // frames 0..99
    const Video middle = film(101, 100);             // 100 dropped: 101..200
    test.insert(test.end(), middle.begin(), middle.end());
    test.push_back(200);                             // 200 repeated: back in step
    const Video rest = film(201, 189);               // 201..389
    test.insert(test.end(), rest.begin(), rest.end());
    ASSERT_EQ(test.size(), 390U);
    const Alignment alignment = align(film(0, 400), test);
    EXPECT_NE(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
}

// The same in a pair found aligned (the 75% window matches inside the reference, the end and 90% reads start
// past its end): the message and the JSON give the reference's length and the common length wrong.
TEST(ContentAlignment, AnAlignedLongerTestSaysTheReferencesRealLength) {
    const Alignment alignment = align(film(0, 850), film(0, 1000));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_EQ(alignment.reference_frames, 850);
    EXPECT_EQ(alignment.common_frames, 850);
    EXPECT_EQ(alignment_message(alignment),
              "Lines up with the reference from the start, and goes on 15.0 s longer than it. The common length is "
              "scored: 0:01:25.000.");
}

// Step 3: pressings, 2026-12-01's real pairs made up.

// Another release's master: the test's pictures with a fixed grain of +-`grain` levels over them, as another
// master's grading and grain differ from the reference's: the fingerprints still match, the PSNR at the offset
// is an encode's least or lower. With `dim`, the frames of those pictures are low in contrast in both videos.
Alignment align_other_master(const Video& reference, const Video& test, int grain,
                             const std::function<bool(long long)>& dim = {}) {
    const auto change = [&](AlignSide side, const Video& video, long long first, Fingerprints& prints) {
        const std::size_t width = static_cast<std::size_t>(prints.width);
        const std::size_t height = static_cast<std::size_t>(prints.height);
        for (std::size_t i = 0; i < prints.luma.size(); ++i) {
            const long long picture = video[static_cast<std::size_t>(first) + i / (width * height)];
            int value = prints.luma[i];
            if (dim && picture >= 0 && dim(picture)) {
                value = 128 + (value - 128) / 6;  // a dim scene: a standard deviation of about 12 levels
            }
            if (side == AlignSide::test) {
                const std::size_t at = i % (width * height);  // the same grain in every frame, by place in the picture
                const int x = static_cast<int>(at % width * 16 / width);
                const int y = static_cast<int>(at / width * 9 / height);
                value += static_cast<int>(sample(-7, x, y)) * (2 * grain + 1) / 256 - grain;
            }
            prints.luma[i] = static_cast<std::uint8_t>(std::clamp(value, 0, 255));
        }
    };
    return align(reference, test, small_options(), {}, change);
}

// Pair 9: another release, 12 frames later throughout (24 in the real pair), every window agreeing; its PSNR at the offset under
// 22 dB but well above its neighbours'. Scored at the offset, and said to compare the two masters.
TEST(ContentAlignment, AnotherReleaseAgreeingAtEveryWindowIsScoredAsComparingMasters) {
    const Alignment alignment = align_other_master(film(0, 1200), with(film(5000, 12), film(0, 1200)), 70);
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, 12);
    ASSERT_FALSE(alignment.checks.empty());
    for (const AlignmentCheck& check : alignment.checks) {
        EXPECT_LT(check.psnr, 22.0) << check.place;  // under the bar: passed by agreement
        EXPECT_TRUE(check.passed && check.by_agreement) << check.place;
    }
    EXPECT_TRUE(alignment_message(alignment).starts_with(
        "Starts 1.2 s later than the reference and lines up after that, but its pictures differ more than an "
        "encode's would"))
        << alignment_message(alignment);
}

// Pair 1 made up: another release with frames dropped partway: the ends trusted at offsets apart, the checks
// under the bar and the windows not agreeing. A drift, not "not sure".
TEST(ContentAlignment, EndsAtOffsetsApartAreADriftEvenUnconfirmed) {
    const Alignment alignment = align_other_master(film(0, 1200), with(film(0, 600), film(612, 588)), 70);
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::drift) << alignment_message(alignment);
    ASSERT_TRUE(alignment.end_offset);
    EXPECT_EQ(*alignment.end_offset, -12);
}

// Pair 7: the same logos, then 15 frames the reference hasn't (another studio's card), then the film:
// the start at offset 0, the rest at +15. The opening is left out and the rest scored at +15.
TEST(ContentAlignment, AnotherOpeningIsLeftOutAndTheRestScored) {
    const Video logos = film(9000, 100);
    const Alignment alignment =
        align(with(logos, film(0, 3000)), with(with(logos, film(7000, 15)), film(0, 3000)));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, 15);
    EXPECT_GE(alignment.head_frames, 115);  // past the card
    EXPECT_LE(alignment.head_frames, 310);  // within the first tenth
    const std::optional<ComparedRange> range = aligned_range(alignment, video_of(310.0), video_of(311.5));
    ASSERT_TRUE(range);
    EXPECT_EQ(range->start, alignment.head_frames - 15);  // the reference's frame beside the test's first scored
    EXPECT_EQ(range->end, 3100);
    EXPECT_TRUE(alignment_message(alignment).starts_with("Its opening, up to "))
        << alignment_message(alignment);
}

// Pair 5 made up: a frame dropped near the end: the rest, in step, is scored, the ending left out.
TEST(ContentAlignment, AFrameDroppedNearTheEndLeavesOutTheEndingAndScoresTheRest) {
    const Alignment alignment = align(film(0, 3000), with(film(0, 2850), film(2851, 149)));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_GE(alignment.tail_frames, 149);
    EXPECT_LE(alignment.tail_frames, 300);
    const std::optional<ComparedRange> range = aligned_range(alignment, video_of(300.0), video_of(299.9));
    ASSERT_TRUE(range);
    EXPECT_EQ(range->start, 0);
    EXPECT_LE(range->end, 2850);  // no frame past the drop
    EXPECT_FALSE(common_length_range(alignment, video_of(300.0), video_of(299.9)));
    EXPECT_TRUE(alignment_message(alignment).starts_with("Its ending, from ")) << alignment_message(alignment);
}

// #365's review, nit 13: 6 frames of other pictures, then the reference from its frame 18 (offset -12): the 6
// are left out, not scored against the reference's 12 to 17.
TEST(ContentAlignment, OtherPicturesBeforeTheFilmAreLeftOutAtTheOffset) {
    const Alignment alignment = align(film(0, 400), with(film(5000, 6), film(18, 382)));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, -12);
    EXPECT_EQ(alignment.head_frames, 6);
    EXPECT_EQ(aligned_range(alignment, video_of(40.0), video_of(38.8)), (ComparedRange{18, 400, RangeUnit::frames}));
    EXPECT_TRUE(alignment_message(alignment).starts_with("Its opening, up to ")) << alignment_message(alignment);
}

// Found on the window check's clips: a logo of a repeating pattern (a test card) both have, then a card only the
// test has: the start window says nothing sure, so the offset is found further in, and at it the logo's frames
// match by chance. The card after them is still left out: the whole opening is looked at.
TEST(ContentAlignment, ACardAfterALogoMatchingByChanceIsStillLeftOut) {
    Video logo;
    for (long long i = 0; i < 20; ++i) {
        logo.push_back(9000 + i % 5);  // repeats every 5 frames: matches itself 15 frames on
    }
    const Alignment alignment =
        align(with(logo, film(0, 1200)), with(with(logo, film(7000, 15)), film(0, 1200)));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, 15);
    EXPECT_EQ(alignment.head_frames, 35);  // the logo's 20 and the card's 15: inside the start's read
    EXPECT_TRUE(alignment_message(alignment).starts_with("Its opening, up to 0:00:03.5,"))
        << alignment_message(alignment);
}

// ---------------------------------------------------------------------------
// Found by an independent review of step 3 (2026-12-01).

// The pairs a run would score for `alignment` (aligned_range and the leads): how many of them show
// different pictures, or -1 where it gives no range. Says what it found.
long long review3_wrong_pairs(const Video& reference, const Video& test, const Alignment& alignment,
                              std::string* said = nullptr) {
    const std::optional<Leads> leads = alignment_leads(alignment);
    const std::optional<ComparedRange> range =
        aligned_range(alignment, video_of(static_cast<double>(reference.size()) / fps),
                      video_of(static_cast<double>(test.size()) / fps));
    std::string text = std::string(outcome_word(alignment.outcome)) + " offset " + std::to_string(alignment.offset) +
                       " head " + std::to_string(alignment.head_frames) + " tail " +
                       std::to_string(alignment.tail_frames) + " common " + std::to_string(alignment.common_frames) +
                       ": " + alignment_message(alignment);
    long long wrong = -1;
    if (leads && range) {
        wrong = 0;
        long long first_wrong = -1;
        for (long long r = range->start; r < range->end; ++r) {
            const long long t = r - leads->source + leads->test;
            const bool same = r >= 0 && t >= 0 && r < static_cast<long long>(reference.size()) &&
                              t < static_cast<long long>(test.size()) &&
                              reference[static_cast<std::size_t>(r)] == test[static_cast<std::size_t>(t)];
            if (!same) {
                ++wrong;
                first_wrong = first_wrong < 0 ? r : first_wrong;
            }
        }
        text += " | range " + std::to_string(range->start) + "-" + std::to_string(range->end) + " leads " +
                std::to_string(leads->source) + "/" + std::to_string(leads->test) + " wrong " +
                std::to_string(wrong) + " first at reference frame " + std::to_string(first_wrong);
    }
    if (said) {
        *said = text;
    }
    return wrong;
}

// Major 1. Another opening longer than the start's read (the start window and what is looked past
// before it): the opening is said to end where the read ended, and the rest of it is scored against
// the reference's other pictures. Here 10 s of other pictures, then the same film; the read is 4 s.
TEST(ContentAlignment, Review3AnOpeningLongerThanTheStartsReadIsLeftOutToItsEnd) {
    const Video reference = with(with(film(9000, 100), film(0, 3000)), film(8000, 20));
    const Video test = with(film(7000, 100), film(0, 3000));
    const Alignment alignment = align(reference, test);
    std::string said;
    EXPECT_EQ(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
    EXPECT_GE(alignment.head_frames, 100) << said;
}

// The same with the two openings of different lengths (11.5 s and 10 s): an offset of +15.
TEST(ContentAlignment, Review3AnOpeningLongerThanTheStartsReadIsLeftOutToItsEndAtAnOffset) {
    const Video reference = with(film(9000, 100), film(0, 3000));
    const Video test = with(film(7000, 115), film(0, 3000));
    const Alignment alignment = align(reference, test);
    std::string said;
    EXPECT_EQ(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
}

// Major 2. An encode's own frames are taken for another opening: any run of frames in the start's
// read whose fingerprints fall under frame_match leaves out everything before it. A dim scene 2 s in
// (a fade), in a test whose pictures differ by +-20 levels (26.7 dB: its checks pass as an encode's).
TEST(ContentAlignment, Review3ADimSceneOfAnEncodeIsNotAnotherOpening) {
    const Video reference = film(0, 1200);
    const Video test = with(film(5000, 12), film(0, 1200));
    const Alignment alignment =
        align_other_master(reference, test, 20, [](long long picture) { return picture >= 20 && picture < 30; });
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    for (const AlignmentCheck& check : alignment.checks) {
        EXPECT_TRUE(check.passed && !check.by_agreement) << check.place;  // an encode, by its PSNR
    }
    EXPECT_LE(alignment.head_frames, 12) << alignment_message(alignment);  // nothing but the lead
    EXPECT_EQ(alignment.common_frames, 1200) << alignment_message(alignment);
}

// The same rule: 4 damaged frames 3 s into an encode (the frames a comparison is made to find) are
// "another logo", and they and the 3 s before them are not scored.
TEST(ContentAlignment, Review3DamagedFramesOfAnEncodeAreNotAnotherOpening) {
    Video test = film(0, 390);
    for (long long i = 30; i < 34; ++i) {
        test[static_cast<std::size_t>(i)] = 5000 + i;
    }
    const Alignment alignment = align(film(0, 400), test);
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_EQ(alignment.head_frames, 0) << alignment_message(alignment);
    EXPECT_EQ(alignment.common_frames, 390) << alignment_message(alignment);
}

// Major 3. With an ending left out, the opening is not looked at (differing_head is not run): other
// pictures first, or an opening out of step, are scored. Step 3's own OtherPicturesBeforeTheFilm
// pair with a frame dropped near the end.
TEST(ContentAlignment, Review3TheOpeningIsLookedAtWhereAnEndingIsLeftOut) {
    const Video reference = film(0, 3000);
    const Video test = with(with(film(5000, 6), film(18, 2832)), film(2851, 149));
    const Alignment alignment = align(reference, test);
    std::string said;
    EXPECT_EQ(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
    EXPECT_EQ(alignment.head_frames, 6) << said;
}

// The same, larger: frames added in the first 16 s (3 of black at 2.5 s, a picture held 8 frames at
// 16 s), 9 more added near the end. Step 2's rules: a drift, not scored.
TEST(ContentAlignment, Review3AnOpeningOutOfStepIsNotScoredWhereAnEndingIsLeftOut) {
    const Video reference = film(0, 3168);
    Video test = with(with(film(0, 25), repeat(-1, 3)), film(25, 137));
    test = with(with(test, repeat(162, 8)), film(162, 2733));
    test = with(with(test, film(60000, 9)), film(2895, 273));
    AlignmentOptions options = small_options();
    options.max_offset_seconds = 6;
    const Alignment alignment = align(reference, test, options);
    std::string said;
    EXPECT_LE(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
}

// Major 4. An ending of other pictures (other logos after the film) is never left out: the end
// window finds nothing, the window at 90 % is in step, and the pair "lines up from the start".
TEST(ContentAlignment, Review3AnEndingOfOtherPicturesIsLeftOut) {
    const Video reference = with(film(0, 3000), film(9000, 100));
    const Video test = with(film(0, 3000), film(7000, 80));
    const Alignment alignment = align(reference, test);
    std::string said;
    EXPECT_LE(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
}

// With another opening too (the usual pressing): step 2's rules said a drift and scored nothing;
// now the opening is left out and "after it, it lines up", the 8 s of other pictures scored.
TEST(ContentAlignment, Review3AnotherOpeningDoesNotScoreAnEndingOfOtherPictures) {
    const Video logos = film(9000, 100);
    const Video reference = with(with(logos, film(0, 3000)), film(9500, 100));
    const Video test = with(with(with(logos, film(7000, 15)), film(0, 3000)), film(7500, 80));
    const Alignment alignment = align(reference, test);
    std::string said;
    EXPECT_LE(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
}

// Minor. Agreement counts a window twice: the 25 % and 75 % windows are tried as an end's further
// windows and again as the middle's. Two windows trusted (black elsewhere) are "3 or more agreeing",
// and checks at 16 dB pass.
TEST(ContentAlignment, Review3AWindowCountsOnceAmongThoseAgreeing) {
    Video reference = film(0, 1200);
    for (long long i = 0; i < 1200; ++i) {
        if (i < 240 || (i >= 560 && i < 660) || i >= 1000) {
            reference[static_cast<std::size_t>(i)] = -1;
        }
    }
    const Video test = with(repeat(-1, 12), reference);
    const Alignment alignment = align_other_master(reference, test, 70);
    std::vector<long long> trusted_at;
    for (const WindowMatch& match : alignment.windows) {
        if (match.verdict == WindowMatch::Verdict::trusted &&
            std::ranges::find(trusted_at, match.test_first) == trusted_at.end()) {
            trusted_at.push_back(match.test_first);
        }
    }
    ASSERT_EQ(trusted_at.size(), 2U);
    for (const AlignmentCheck& check : alignment.checks) {
        EXPECT_FALSE(check.by_agreement) << check.place << " at " << check.psnr << " dB";
    }
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::uncertain) << alignment_message(alignment);
}

// Minor. A check that failed for the right reason passes by agreement: an encode (its other check
// at 100 dB) with black added twice near the end, the 90 % window's check across the first of them at
// 14.5 dB. Step 2's rules: "not sure". Now scored, the last 5 s out of step.
// (Taken in step 3's fixes: a low check may still pass by agreement, a damaged frame being what a
// comparison finds, but it doesn't say "another release" beside one at an encode's PSNR, and the frames
// out of step near the end are the ending's frame by frame look's: none of them is scored.)
TEST(ContentAlignment, Review3ACheckFarBelowTheOthersIsNotPassedByAgreement) {
    const Video reference = film(0, 914);
    Video test = with(with(film(0, 24), repeat(-1, 9)), film(24, 823));
    test = with(with(test, repeat(-1, 10)), film(847, 15));
    test = with(with(test, repeat(-1, 7)), film(862, 52));
    AlignmentOptions options = small_options();
    options.max_offset_seconds = 6;
    const Alignment alignment = align(reference, test, options);
    std::string said;
    const long long wrong = review3_wrong_pairs(reference, test, alignment, &said);
    EXPECT_FALSE(compares_masters(alignment)) << said;
    EXPECT_LE(wrong, 0) << said;  // the 9 black frames in place of the film's, at most
}

// Minor. A still card (or a held picture) before the film is not left out: stills "say nothing".
// Step 3's own OtherPicturesBeforeTheFilm pair with the 6 other frames a still.
TEST(ContentAlignment, Review3AStillCardBeforeTheFilmIsLeftOut) {
    const Video reference = film(0, 400);
    const Video test = with(repeat(-2, 6), film(18, 382));
    const Alignment alignment = align(reference, test);
    std::string said;
    EXPECT_EQ(review3_wrong_pairs(reference, test, alignment, &said), 0) << said;
    EXPECT_EQ(alignment.head_frames, 6) << said;
}

// Minor. Another opening and another ending (both at offsets of their own) is a drift over the whole
// film; the sentence for both ("Its opening, up to ..., and its ending, from ...") is never said.
TEST(ContentAlignment, Review3AnotherOpeningAndAnotherEndingAreBothLeftOut) {
    const Video logos = film(9000, 100);
    const Video reference = with(logos, film(0, 3000));
    const Video test = with(with(with(logos, film(7000, 15)), film(0, 2850)), film(2851, 149));
    const Alignment alignment = align(reference, test);
    EXPECT_NE(alignment.outcome, Alignment::Outcome::drift) << alignment_message(alignment);
    EXPECT_GT(alignment.head_frames, 0);
    EXPECT_GT(alignment.tail_frames, 0);
}

// Minor. Another opening is found only where the first halving window (beside the middle one, at
// 50 %) is trusted: a black scene there, and the pair is a drift "between 0:00:00 and 0:05:10".
TEST(ContentAlignment, Review3ABlackSceneAtTheMiddleDoesNotMakeAnotherOpeningADrift) {
    const Video logos = film(9000, 100);
    Video reference = with(logos, film(0, 3000));
    Video test = with(with(logos, film(7000, 15)), film(0, 3000));
    for (long long i = 1500; i < 1600; ++i) {
        test[static_cast<std::size_t>(i)] = -1;
        reference[static_cast<std::size_t>(i - 15)] = -1;
    }
    const Alignment alignment = align(reference, test);
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_GT(alignment.head_frames, 0);
}

// Minor. The opening left out ends where the sixth halving window ends, a 64th of the film in, not
// near where the pictures part: 11.5 s of opening in a 50 min film, 48.9 s left out.
TEST(ContentAlignment, Review3TheOpeningLeftOutEndsNearWhereItDiffers) {
    const Video logos = film(9000, 100);
    const Alignment alignment =
        align(with(logos, film(0, 30000)), with(with(logos, film(7000, 15)), film(0, 30000)));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_GE(alignment.head_frames, 115);
    EXPECT_LE(alignment.head_frames, 115 + 2 * 40) << alignment_message(alignment);  // two windows' worth
}

// Nit. Another release with another opening: the message says the opening only, and nothing of the
// scores comparing two masters (its checks passed by agreement, at 16 dB).
TEST(ContentAlignment, Review3AnotherReleaseWithAnotherOpeningStillSaysItComparesMasters) {
    const Video logos = film(9000, 100);
    const Video reference = with(logos, film(0, 3000));
    const Video test = with(with(logos, film(7000, 15)), film(0, 3000));
    const Alignment alignment = align_other_master(reference, test, 70);
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    ASSERT_TRUE(std::ranges::any_of(alignment.checks, [](const AlignmentCheck& check) { return check.by_agreement; }));
    EXPECT_NE(alignment_message(alignment).find("another release"), std::string::npos)
        << alignment_message(alignment);
}

// Held: a part left out, and checks by agreement or flat, read back from JSON as written.
TEST(ContentAlignment, Review3HeldAPartLeftOutReadsBackFromJson) {
    const Video logos = film(9000, 100);
    const Alignment alignment =
        align_other_master(with(logos, film(0, 3000)), with(with(logos, film(7000, 15)), film(0, 3000)), 70);
    const std::optional<Alignment> back = alignment_from_json(nlohmann::json::parse(alignment_json(alignment).dump()));
    ASSERT_TRUE(back);
    EXPECT_EQ(back->head_frames, alignment.head_frames);
    EXPECT_EQ(back->tail_frames, alignment.tail_frames);
    EXPECT_EQ(back->common_frames, alignment.common_frames);
    ASSERT_EQ(back->checks.size(), alignment.checks.size());
    for (std::size_t i = 0; i < back->checks.size(); ++i) {
        EXPECT_EQ(back->checks[i].by_agreement, alignment.checks[i].by_agreement);
        EXPECT_EQ(back->checks[i].flat, alignment.checks[i].flat);
    }
    EXPECT_EQ(alignment_message(*back), alignment_message(alignment));
}

// The review's unconfirmed "drift outranks not sure" on two films: the same studio's logos first and last
// match at their ends alone, at offsets apart. Not "frames dropped": the middle is another film's.
TEST(ContentAlignment, TwoFilmsSharingLogosAreNotADrift) {
    const Video opening = film(9000, 60);
    const Video closing = film(9500, 60);
    const Video reference = with(with(opening, film(0, 1200)), closing);
    const Video test = with(with(opening, film(20000, 1210)), closing);
    const Alignment alignment = align(reference, test);
    EXPECT_NE(alignment.outcome, Alignment::Outcome::drift) << alignment_message(alignment);
    EXPECT_NE(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_NE(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
}

// #369's review: a pair lined up from the start whose opening and ending are dark (or a fade, or low in
// detail) says nothing frame by frame, so its look never settled and read window after window, each a read
// of its own, as far as a tenth of the film. Nothing differing through the ends' own windows ends the look
// there: it reads no more than those windows, and the pair is scored whole.
TEST(ContentAlignment, ADarkOpeningAndEndingEndTheFrameLookAtTheirFirstWindow) {
    const Video video = with(with(repeat(-1, 400), film(0, 3200)), repeat(-1, 400));
    int reads = 0;
    const Alignment alignment = align(video, video, small_options(), {},
                                      [&reads](AlignSide, const Video&, long long, const Fingerprints&) { ++reads; });
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_EQ(alignment.head_frames, 0);
    EXPECT_EQ(alignment.tail_frames, 0);
    // The windows' and checks' reads, and none of the look's past the ends' windows: it read 40 more before.
    EXPECT_LE(reads, 40) << reads;
}

// #369's review: another opening, a middle window trusted, and the end's window finding nothing trusted (a
// dark ending, over the end's own window and its 90 % and 75 % ones) left the body with no check at all,
// which confirmed it. A middle window now confirms it.
TEST(ContentAlignment, AnotherOpeningWithAnEmptyEndingIsConfirmedByAMiddleWindow) {
    const Video logos = film(9000, 100);
    const Video ending = repeat(-1, 1300);
    const Alignment alignment = align(with(with(logos, film(0, 3000)), ending),
                                      with(with(with(logos, film(7000, 15)), film(0, 3000)), ending));
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::offset) << alignment_message(alignment);
    EXPECT_EQ(alignment.offset, 15);
    EXPECT_TRUE(std::ranges::any_of(alignment.checks, [&alignment](const AlignmentCheck& check) {
        return check.offset == alignment.offset && check.passed;
    })) << alignment_message(alignment);
}

}  // namespace
}  // namespace vml
