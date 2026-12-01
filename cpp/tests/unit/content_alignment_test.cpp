// Lining two videos up by content (content_alignment.h, pair_alignment.h),
// on made-up fingerprints: a "film" of moving noise with a cut every second,
// read through a fake reader, so that no test decodes a video.
#include "vml/content_alignment.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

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

Alignment align(const Video& reference, const Video& test, const AlignmentOptions& options = small_options(),
                const std::function<void(double)>& progress = {}) {
    const FingerprintReader reader = [&](AlignSide side, long long first, long long max_frames, int width, int height,
                                         const std::function<bool(const Fingerprints&)>& enough,
                                         const std::function<void(double)>& read_progress) {
        if (read_progress) {
            read_progress(0.5);
        }
        return read(side == AlignSide::reference ? reference : test, first, max_frames, width, height, enough);
    };
    return align_with(read_each(reader), fps, static_cast<long long>(reference.size()),
                      static_cast<long long>(test.size()), 32, 18, options, CancelToken(), {}, progress);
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
    EXPECT_TRUE(range->in_frames);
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
    EXPECT_EQ(alignment_leads(delayed), (AlignmentLeads{0, 7}));
    EXPECT_EQ(aligned_range(delayed, video_of(40.0), video_of(40.7)), (ComparedRange{0, 400, true}));
    EXPECT_EQ(alignment_message(delayed),
              "Starts 0.700 s later than the reference: its first frames are passed over, and the rest lines up. "
              "The common length is scored: 0:00:40.000.");
    // The test cut 12 frames into the reference's start: offset -12, the reference's first 12 passed over.
    const Alignment trimmed = align(film(0, 400), film(12, 388));
    EXPECT_EQ(trimmed.outcome, Alignment::Outcome::offset) << alignment_message(trimmed);
    EXPECT_EQ(trimmed.offset, -12);
    EXPECT_EQ(alignment_leads(trimmed), (AlignmentLeads{12, 0}));
    // The reference's frames: from its lead, as many as both have.
    EXPECT_EQ(aligned_range(trimmed, video_of(40.0), video_of(38.8)), (ComparedRange{12, 400, true}));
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
    EXPECT_FALSE(needs_alignment_check(reference, video_of(39.0), ComparedRange{0, 20, false}, false));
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

    const std::filesystem::path base =
        std::filesystem::temp_directory_path() / ("vml_alignment_" + std::to_string(std::random_device()()));
    const AlignmentOptions options;
    const std::string key = alignment_key("aaa", "bbb", CropChoice(), options);
    EXPECT_FALSE(load_saved_alignment(base, key));
    save_alignment(base, key, alignment);
    const std::optional<Alignment> saved = load_saved_alignment(base, key);
    ASSERT_TRUE(saved);
    EXPECT_EQ(saved->outcome, Alignment::Outcome::drift);
    EXPECT_EQ(saved->seconds, 0.0);
    // Damaged: none, not an error.
    std::ofstream(alignment_store_folder(base) / (key + ".json")) << "{\"format\": \"alignment-1\", \"alignment\": 3";
    EXPECT_FALSE(load_saved_alignment(base, key));
    std::filesystem::remove_all(base);
    // The key changes with each file, the black bars and the thresholds.
    EXPECT_NE(key, alignment_key("aaa", "ccc", CropChoice(), options));
    EXPECT_NE(key, alignment_key("bbb", "aaa", CropChoice(), options));
    EXPECT_NE(key, alignment_key("aaa", "bbb", CropChoice(CropMode::none), options));
    EXPECT_NE(key, alignment_key("aaa", "bbb", CropChoice(CropMode::manual, CropEdges{2, 0, 0, 0}), options));
    AlignmentOptions wider = options;
    wider.max_offset_seconds = 10;
    EXPECT_NE(key, alignment_key("aaa", "bbb", CropChoice(), wider));
    AlignmentOptions fewer_middles = options;  // #363's review: these were left out
    fewer_middles.interior_probes = {0.50};
    EXPECT_NE(key, alignment_key("aaa", "bbb", CropChoice(), fewer_middles));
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
            changed.wait(lock, [&] { return end_reading; });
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
    EXPECT_THROW(align_with(reader, fps, 400, 390, 32, 18, small_options(), CancelToken()), std::runtime_error);
    EXPECT_TRUE(end_cancelled);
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

}  // namespace
}  // namespace vml
