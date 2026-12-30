// Synthetic moving noise, one cut per second. No decoder or media file required.
#include "vml/decoder_capabilities.h"
#include "vml/content_alignment.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <initializer_list>
#include <iterator>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "aligner.h"
#include "alignment_matching.h"
#include "keyframe_places.h"
#include "reference.h"
#include "sample_search.h"
#include "small_reads.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/file_fingerprint.h"
#include "vml/geometry.h"
#include "vml/pair_alignment.h"

namespace vml {
namespace {

constexpr double fps = 10.0;

std::uint8_t sample(long long scene, int x, int y) {
    std::uint64_t h = static_cast<std::uint64_t>(scene) * 0x9E3779B97F4A7C15ULL ^
                      (static_cast<std::uint64_t>(x) * 0xC2B2AE3D27D4EB4FULL) ^
                      (static_cast<std::uint64_t>(y) * 0x165667B19E3779F9ULL);
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 32;
    return static_cast<std::uint8_t>(h & 0xFF);
}

// A cut every ten frames, moving a cell to the right per frame. All resolutions
// sample the same 16 by 9 cells. Negative IDs stand for black (-1) or a still (-2).
void add_frame(std::vector<std::uint8_t>& luma, long long picture, int width, int height) {
    if (picture == -1) {
        luma.insert(luma.end(), static_cast<std::size_t>(width * height), 16);
        return;
    }
    const auto scene = picture == -2 ? -1 : picture / 10;
    const int shift = picture == -2 ? 0 : static_cast<int>(picture % 10);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            luma.push_back(sample(scene, (x * 16 / width + shift) % 64, y * 9 / height));
        }
    }
}

using Video = std::vector<long long>;

Video film(long long first, long long count) {
    Video video(static_cast<std::size_t>(count));
    std::iota(video.begin(), video.end(), first);
    return video;
}

// A sequence of original frame numbers lets us check the pictures actually paired for scoring.
Video join(std::initializer_list<Video> sections) {
    Video video;
    for (const Video& section : sections) {
        video.insert(video.end(), section.begin(), section.end());
    }
    return video;
}

Video loop(long long first, int count) {
    Video video = film(0, count);
    for (auto& picture : video) {
        picture = first + picture % 5;
    }
    return video;
}

Video repeat(long long picture, long long count) { return Video(static_cast<std::size_t>(count), picture); }

Fingerprints read(const Video& video, long long first, long long max_frames, int width, int height,
                  const std::function<bool(const Fingerprints&)>& enough) {
    Fingerprints prints;
    prints.width = width;
    prints.height = height;
    prints.first = first;
    for (auto n = first; n < std::ssize(video) && prints.count() < max_frames; ++n) {
        add_frame(prints.luma, video[static_cast<std::size_t>(n)], width, height);
        if (enough && enough(prints)) {
            return prints;
        }
    }
    prints.reached_end = prints.count() < max_frames;
    return prints;
}

AlignmentOptions small_options(double max_offset = 2) {
    AlignmentOptions options;
    options.window_seconds = 4;
    options.max_offset_seconds = max_offset;
    options.skip_seconds = 3;
    options.fingerprint_width = 16;
    options.fingerprint_height = 9;
    options.confirm_frames = 8;
    return options;
}

using Change = std::function<void(AlignSide side, const Video& video, long long first, Fingerprints& prints)>;

Alignment align(const Video& reference, const Video& test, const AlignmentOptions& options = small_options(),
                const std::function<void(double)>& progress = {}, const Change& change = {}, long long center = 0) {
    const FingerprintReader reader = [&](AlignSide side, long long first, long long count, int width, int height,
                                          const auto& enough, const auto& report) {
        if (report) {
            report(0.5);
        }
        const Video& video = side == AlignSide::reference ? reference : test;
        auto prints = read(video, first, count, width, height, enough);
        if (change) {
            change(side, video, first, prints);
        }
        return prints;
    };
    return align_with(read_each(reader), fps, std::ssize(reference), std::ssize(test), 32, 18, options,
                      CancelToken(), {}, progress, center);
}

VideoInfo video_of(double seconds) {
    auto info = test::video(640, 360, "Y:/vml-test/clips/video.mkv");
    info.format_name = "matroska,webm";
    info.codec_name = "h264";
    info.fps = info.nominal_fps = info.average_fps = fps;
    info.duration = seconds;
    return info;
}

alignment_parts::KeyframePlaces places_of(const Video& clip, const Video& reference, std::size_t apart) {
    using namespace alignment_parts;
    KeyframePrints keyframes;
    for (std::size_t frame = 0; frame < reference.size(); frame += apart) {
        keyframes.at.push_back(static_cast<double>(frame) / fps);
        add_frame(keyframes.luma, reference[frame], keyframe_print_width, keyframe_print_height);
    }
    return {read(clip, 0, std::ssize(clip), keyframe_print_width, keyframe_print_height, nullptr),
            keyframes, std::ssize(reference), fps};
}

TEST(ContentAlignment, AFilmsKeyframesTellWhereAClipMayBe) {
    const Video reference = join({film(0, 600), film(300, 100), film(700, 300)});
    const auto at_700 = places_of(film(700, 120), reference, 30);
    const auto best = at_700.best(29.0);
    ASSERT_EQ(best.size(), 1U);
    EXPECT_NEAR(static_cast<double>(best.front()), 700, 5);  // half a second at 10 fps
    EXPECT_FALSE(at_700.any_open());

    std::vector<long long> twice = places_of(film(300, 90), reference, 30).best(29.0);
    std::ranges::sort(twice);
    ASSERT_EQ(twice.size(), 2U);
    EXPECT_NEAR(static_cast<double>(twice[0]), 300, 5);
    EXPECT_NEAR(static_cast<double>(twice[1]), 600, 5);

    const auto elsewhere = places_of(film(5000, 120), reference, 30);
    EXPECT_TRUE(elsewhere.best(29.0).empty());
    EXPECT_FALSE(elsewhere.any_open());

    const auto too_few = places_of(film(5000, 120), reference, 200);
    EXPECT_TRUE(too_few.best(29.0).empty());
    EXPECT_TRUE(too_few.any_open());
    EXPECT_FALSE(too_few.would_tell().empty());

    const auto black = places_of(repeat(-1, 120), join({film(0, 300), repeat(-1, 400)}), 30);
    EXPECT_TRUE(black.best(29.0).empty());
    EXPECT_TRUE(black.any_open());
}

void expect_round_trip(Alignment alignment) {
    alignment.seconds = 0;
    const auto json = alignment_json(alignment).dump();
    const auto back = alignment_from_json(nlohmann::json::parse(json));
    ASSERT_TRUE(back);
    EXPECT_EQ(alignment_json(*back).dump(), json);
    EXPECT_EQ(back->outcome, alignment.outcome);
    EXPECT_EQ(back->offset, alignment.offset);
    EXPECT_EQ(back->end_offset, alignment.end_offset);
    EXPECT_EQ(back->drift_between, alignment.drift_between);
    EXPECT_EQ(back->searched_whole, alignment.searched_whole);
    EXPECT_EQ(back->found_at, alignment.found_at);
    EXPECT_EQ(back->not_ruled_out, alignment.not_ruled_out);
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

TEST(ContentAlignment, WholeReferenceSearchDistinguishesAmbiguityFromNoMatch) {
    const auto at = [](Alignment::Outcome outcome, long long offset) {
        Alignment look;
        look.fps = fps;
        look.outcome = outcome;
        look.offset = offset;
        look.test_frames = 200;
        return look;
    };
    const Alignment nothing = at(Alignment::Outcome::no_match, 0);
    // A window matching two places equally well.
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
    using enum Alignment::Outcome;
    using Reason = Alignment::NotRuledOut;
    const auto check = [&](const char* name, SamplePlaces places, std::vector<Alignment> proofs, double seconds,
                           Alignment::Outcome expected, Reason why = Alignment::NotRuledOut::no, std::vector<long long> matches = {}) {
        SCOPED_TRACE(name);
        PairAlignmentRequest request;
        request.reference = video_of(3600);
        request.test = video_of(seconds);
        // Only the two-minute clip has an unrelated opening and must retry in the middle.
        const bool retry = seconds == 120;
        std::vector<long long> starts, tried;
        const auto find = [&](const FrameSpan& part, const auto&) {
            starts.push_back(part.first);
            return retry && part.first == 0 ? SamplePlaces{} : places;
        };
        const auto prove = [&](long long where, const auto&) {
            tried.push_back(where);
            return tried.size() <= proofs.size() ? proofs[tried.size() - 1] : nothing;
        };
        const Alignment found = align_sample(request, find, prove, {}, {});
        EXPECT_EQ(starts, retry ? (std::vector<long long>{0, 300}) : std::vector<long long>{0});
        if (proofs.size() > places.offsets.size()) places.offsets.push_back(0);  // final near-start search
        EXPECT_EQ(tried, places.offsets);
        if (expected == offset) {
            EXPECT_EQ(found.offset, proofs.back().offset);
        }
        EXPECT_TRUE(found.searched_whole);
        EXPECT_EQ(found.outcome, expected);
        EXPECT_EQ(found.not_ruled_out, why);
        EXPECT_EQ(found.found_at, matches);
        expect_round_trip(found);
    };
    check("found at its second place", {{-900, -5000}, true}, {nothing, at(offset, -5000)}, 20, offset);
    check("found in the middle", {{-3800}, true}, {at(offset, -3807)}, 120, offset);
    check("a scene twice", {{-900, -5000}, true}, {at(offset, -900), at(offset, -5000)}, 20, uncertain,
          Reason::no, {900, 5000});
    check("a loop of 15 s", {{-900}, true}, {twice(-900, 150)}, 20, uncertain, Reason::no, {900, 1050});
    check("a still scene, 3 frames", {{-900}, true}, {twice(-900, 3), nothing}, 20, uncertain);
    check("no keyframe, found at start", {{}, true}, {at(aligned, 0)}, 20, aligned);
    check("nowhere", {{}, true}, {nothing}, 20, no_match);
    check("nowhere, too short", {}, {nothing}, 20, uncertain, Reason::too_short);
    check("nowhere, places left open", {}, {nothing}, 60, uncertain, Reason::other);
    check("no index", {{}, false, true}, {nothing}, 20, uncertain, Reason::no_index);
}

TEST(ContentAlignment, ASampleFromFarIntoTheReferenceIsFoundAndScored) {
    const Video reference = film(0, 3000);
    const Video test = film(1800, 300);
    EXPECT_NE(align(reference, test).outcome, Alignment::Outcome::offset);  // offsets up to 2 s: not reached
    EXPECT_TRUE(may_be_a_sample(fps, 3000, 300, small_options()));
    EXPECT_FALSE(may_be_a_sample(fps, 400, 390, small_options()));
    const Alignment found = align(reference, test, small_options(), {}, {}, -1800 + 7);
    EXPECT_EQ(found.outcome, Alignment::Outcome::offset) << alignment_message(found);
    EXPECT_EQ(found.offset, -1800);
    EXPECT_EQ(found.common_frames, 300);
    EXPECT_TRUE(part_of_reference(found));
    EXPECT_EQ(alignment_message(found),
              "A part of the reference, from its 0:03:00.000 (frame 1800): that part is scored: 0:00:30.000.");
    const VideoInfo source = video_of(300);
    const VideoInfo clip = video_of(30);
    const Leads leads{1800, 0};
    const ComparedRange given{1800, 2000, RangeUnit::frames};
    EXPECT_EQ(lead_common_range(source, clip, {}, leads), (ComparedRange{1800, 2100, RangeUnit::frames}));
    EXPECT_FALSE(lead_common_range(source, clip, {}, {}));
    EXPECT_FALSE(lead_common_range(source, clip, given, leads));
    EXPECT_FALSE(lead_common_range(source, video_of(120), {}, leads));
}

// Compare actual picture identities, including the leads used for a trimmed run.
// A refused comparison is acceptable only for the deliberately ambiguous pairs.
void expect_matching_pictures(const Video& reference, const Video& test, const Alignment& alignment,
                              bool required = true) {
    SCOPED_TRACE(alignment_message(alignment));
    const auto leads = alignment_leads(alignment);
    const auto range = aligned_range(alignment, video_of(static_cast<double>(reference.size()) / fps),
                                    video_of(static_cast<double>(test.size()) / fps));
    if (!leads || !range) {
        EXPECT_FALSE(required);
        return;
    }
    ASSERT_GE(range->start, 0);
    ASSERT_LE(range->end, std::ssize(reference));
    ASSERT_LT(range->start, range->end);
    for (long long r = range->start; r < range->end; ++r) {
        const auto t = r - leads->source + leads->test;
        ASSERT_GE(t, 0);
        ASSERT_LT(t, std::ssize(test));
        ASSERT_EQ(reference[static_cast<std::size_t>(r)], test[static_cast<std::size_t>(t)]) << r << " vs " << t;
    }
}

TEST(ContentAlignment, OnlyCommonFramesWithinTheShorterDurationAreScored) {
    const Video source = film(0, 400);
    const Video test = film(0, 390);
    std::vector<double> progress;
    const auto shorter = align(source, test, small_options(), [&](double share) { progress.push_back(share); });
    EXPECT_EQ(shorter.outcome, Alignment::Outcome::aligned);
    EXPECT_EQ(shorter.offset, 0);
    EXPECT_EQ(shorter.common_frames, 390);
    EXPECT_TRUE(shorter.test_counted);
    ASSERT_EQ(shorter.checks.size(), 2U);
    EXPECT_TRUE(shorter.checks.front().passed);
    EXPECT_EQ(alignment_message(shorter),
              "Lines up with the reference from the start; the reference goes on 1.0 s longer. The common length is "
              "scored: 0:00:39.000.");
    ASSERT_FALSE(progress.empty());
    EXPECT_TRUE(std::ranges::is_sorted(progress));
    EXPECT_EQ(progress.back(), 1.0);
    EXPECT_EQ(common_length_range(shorter, video_of(40), video_of(39)), (ComparedRange{0, 390, RangeUnit::frames}));
    EXPECT_EQ(common_length_range(shorter, video_of(40), video_of(38.9)), (ComparedRange{0, 389, RangeUnit::frames}));

    const auto longer = align(film(0, 850), film(0, 1000));
    ASSERT_EQ(longer.outcome, Alignment::Outcome::aligned);
    EXPECT_EQ(longer.reference_frames, 850);
    EXPECT_EQ(longer.common_frames, 850);
    EXPECT_EQ(alignment_message(longer),
              "Lines up with the reference from the start, and goes on 15.0 s longer than it. The common length is "
              "scored: 0:01:25.000.");
    const auto past_end = align(film(0, 100), source);
    EXPECT_EQ(past_end.reference_frames, 100);
    if (common_length_safe(past_end)) {
        EXPECT_LE(past_end.common_frames, 100);
    }
}

TEST(ContentAlignment, LeadsPairTheRightFramesAfterAnIntroOrTrim) {
    const Video source = film(0, 400);
    const auto check = [&](const char* name, const Video& test, long long offset, Leads leads,
                           ComparedRange range, const char* message) {
        SCOPED_TRACE(name);
        const auto result = align(source, test);
        const auto clip = video_of(static_cast<double>(test.size()) / fps);
        EXPECT_EQ(result.outcome, Alignment::Outcome::offset);
        EXPECT_EQ(result.offset, offset);
        EXPECT_EQ(result.common_frames, range.end - range.start);
        EXPECT_EQ(alignment_leads(result), leads);
        EXPECT_EQ(aligned_range(result, video_of(40), clip), range);
        EXPECT_FALSE(common_length_range(result, video_of(40), clip));
        EXPECT_EQ(alignment_message(result), message);
        expect_matching_pictures(source, test, result);

        // A drift verdict must suppress even a stale, nonzero lead and range.
        auto drift = result;
        drift.outcome = Alignment::Outcome::drift;
        EXPECT_FALSE(alignment_leads(drift));
        EXPECT_FALSE(aligned_range(drift, video_of(40), clip));
    };
    check("seven black frames", join({repeat(-1, 7), source}), 7, {0, 7}, {0, 400, RangeUnit::frames},
          "Starts 0.700 s later than the reference: its first frames are passed over, and the rest lines up. "
          "The common length is scored: 0:00:40.000.");
    check("first twelve cut", film(12, 388), -12, {12, 0}, {12, 400, RangeUnit::frames},
          "Starts 1.2 s earlier than the reference: the reference's first frames are passed over, and the rest "
          "lines up. The common length is scored: 0:00:38.800.");
}

void expect_cached_drift(Alignment alignment) {
    expect_round_trip(alignment);
    alignment.seconds = 3.5;  // A cached result must clear even a nonzero elapsed time.
    EXPECT_FALSE(alignment_from_json(nlohmann::json::object({{"outcome", "sideways"}})));
    EXPECT_FALSE(alignment_from_json(nlohmann::json::object({{"outcome", "drift"}})));

    const test::Folder folder;
    const auto& base = folder.path();
    PairAlignmentRequest request;
    request.saved_folder = base;
    request.save = false;
    request.reference.path = folder.write("reference.mkv", "reference");
    request.test.path = folder.write("test.mkv", "dropped frames");
    request.crops = CropChoice(CropMode::none);
    const auto key = alignment_key(sampled_file_hash(request.reference.path).value(),
                                   sampled_file_hash(request.test.path).value(), request.crops, request.options);
    EXPECT_FALSE(load_saved_alignment(base, key));
    save_alignment(base, key, alignment);
    std::vector<double> progress;
    const auto check = [&] {
        return check_pair_alignment(request, CancelToken(), {}, [&](double value) { progress.push_back(value); });
    };
    const auto saved = check();
    ASSERT_TRUE(saved.from_saved);
    EXPECT_EQ(saved.alignment.outcome, Alignment::Outcome::drift);
    EXPECT_EQ(saved.alignment.drift_between, alignment.drift_between);
    EXPECT_EQ(saved.alignment.end_offset, alignment.end_offset);
    EXPECT_EQ(saved.alignment.seconds, 0.0);
    EXPECT_FALSE(saved.common);
    EXPECT_EQ(progress, std::vector<double>{1.0});

    // A fresh search needs a frame rate. Leave it unknown so a miss stops before decoding.
    const auto expect_miss = [&] {
        progress.clear();
        EXPECT_EQ(test::rejection<std::runtime_error>(check), "the videos' frame rate is not known");
        EXPECT_TRUE(progress.empty());
    };
    request.center = -7;
    expect_miss();
    request.center.reset();
    request.read_saved = false;
    expect_miss();

    // Damaged: none, not an error.
    for (const char* damaged : {R"({"format": "alignment-1", "alignment": 3)", R"({"format": 1, "alignment": {}})",
                                R"({"format": "alignment-1", "alignment": 3})", R"({"format": "alignment-1"})",
                                R"({"format": null, "alignment": {}})", R"({"alignment": {}})", "[]"}) {
        SCOPED_TRACE(damaged);
        test::write_verified_fixture(alignment_store_folder(base) / (key + ".json"), damaged);
        EXPECT_FALSE(load_saved_alignment(base, key));
    }
    // An unreadable file cannot reuse another file's empty key.
    save_alignment(base, "", alignment);
    EXPECT_FALSE(load_saved_alignment(base, ""));
}

TEST(ContentAlignment, DroppedFramesAreDetectedEvenWhenARepeatRestoresTheOffset) {
    const Alignment drift = align(film(0, 400), join({film(0, 200), film(205, 195)}));
    EXPECT_EQ(drift.outcome, Alignment::Outcome::drift) << alignment_message(drift);
    EXPECT_EQ(drift.offset, 0);
    EXPECT_EQ(drift.end_offset, -5);
    EXPECT_TRUE(drift.drift_between && drift.drift_between->first <= 200 && drift.drift_between->second >= 200);
    EXPECT_EQ(drift.common_frames, 0);
    EXPECT_FALSE(common_length_safe(drift));
    EXPECT_TRUE(alignment_message(drift).starts_with("Frames dropped in the test video between "))
        << alignment_message(drift);

    expect_cached_drift(drift);

    // Drop 100, then repeat 200 to put the end back in step.
    const Video test = join({film(0, 100), film(101, 100), film(200, 190)});
    const auto result = align(film(0, 400), test);
    EXPECT_NE(result.outcome, Alignment::Outcome::aligned) << alignment_message(result);
}

TEST(ContentAlignment, MotionAfterBlackOrStillFramesCanStillEstablishAlignment) {
    const Video opening = join({repeat(-1, 20), repeat(-2, 10)});
    const auto start = align(join({opening, film(0, 400)}), join({opening, film(0, 390)}));
    EXPECT_EQ(start.outcome, Alignment::Outcome::aligned);
    ASSERT_FALSE(start.windows.empty());
    EXPECT_GE(start.windows.front().test_first, 30);

    const Video body = film(0, 400);
    const auto end = align(join({body, repeat(-2, 60)}), join({body, repeat(-2, 50)}));
    EXPECT_EQ(end.outcome, Alignment::Outcome::aligned);
    ASSERT_GE(end.windows.size(), 2U);
    EXPECT_EQ(end.windows[1].place, "end");
    EXPECT_LE(end.windows[1].test_end, 401);  // The cut into the still counts as motion.

    auto slides = body;
    for (auto& frame : slides) {
        frame = frame / 30 * 10;
    }
    const auto result = align(slides, Video(slides.begin(), slides.begin() + 390));
    EXPECT_EQ(result.outcome, Alignment::Outcome::aligned);
    EXPECT_TRUE(common_length_safe(result));

    const auto still = read(repeat(-2, 200), 0, 200, 16, 9, nullptr);
    EXPECT_NE(match_window(still, 50, 90, still, -20, 20, small_options()).verdict, WindowMatch::Verdict::trusted);
}

TEST(ContentAlignment, AnotherFilmIsNoMatchAfterTryingTheMiddleToo) {
    const Alignment alignment = align(film(0, 400), film(100000, 380));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::no_match) << alignment_message(alignment);
    EXPECT_EQ(alignment.common_frames, 0);
    // The matcher tries all fallback windows even when neither end matches.
    EXPECT_EQ(std::ranges::count_if(alignment.windows,
                                    [](const WindowMatch& match) { return !match.place.ends_with("(middle)"); }),
              6);
    EXPECT_EQ(alignment_message(alignment),
              "Couldn't line these up: the test video's pictures are not found in the reference. Not scored.");

    // Matching logos on unrelated films cannot establish a drift.
    const Video opening = film(9000, 60);
    const Video closing = film(9500, 60);
    const auto logos = align(join({opening, film(0, 1200), closing}), join({opening, film(20000, 1210), closing}));
    EXPECT_NE(logos.outcome, Alignment::Outcome::drift);
    EXPECT_NE(logos.outcome, Alignment::Outcome::aligned);
    EXPECT_NE(logos.outcome, Alignment::Outcome::offset);
}

TEST(ContentAlignment, AmbiguousEndsUseInteriorWindows) {
    const Video start = join({loop(5000, 40), film(0, 400)});
    const auto delayed = align(join({start, repeat(-1, 40)}), join({repeat(-1, 12), start, repeat(-1, 20)}));
    EXPECT_EQ(delayed.outcome, Alignment::Outcome::offset);
    EXPECT_EQ(delayed.offset, 12);
    EXPECT_GT(delayed.windows.size(), 2U);

    // Repeating credits cover the end and the 90% window, leaving a match at 75%.
    const Video body = film(0, 400);
    const auto alignment = align(join({body, loop(5000, 70)}), join({body, loop(5000, 60)}));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    ASSERT_GE(alignment.windows.size(), 4U);  // then the middle ones
    EXPECT_EQ(alignment.windows[1].verdict, WindowMatch::Verdict::ambiguous);
    EXPECT_EQ(alignment.windows[2].place, "90%");
    EXPECT_NE(alignment.windows[2].verdict, WindowMatch::Verdict::trusted);
    EXPECT_EQ(alignment.windows[3].place, "75%");
    EXPECT_EQ(alignment.windows[3].verdict, WindowMatch::Verdict::trusted);
}

TEST(ContentAlignment, OneEndAtZeroAndTheOtherUnclearIsUncertainButSafeToScore) {
    const Video body = film(0, 100);
    const auto alignment = align(join({body, loop(5000, 300)}), join({body, loop(5000, 280)}));
    EXPECT_EQ(alignment.outcome, Alignment::Outcome::uncertain) << alignment_message(alignment);
    EXPECT_TRUE(common_length_safe(alignment));
    EXPECT_GT(alignment.common_frames, 0);
    EXPECT_TRUE(common_length_range(alignment, video_of(40.0), video_of(38.0)));
    EXPECT_TRUE(alignment_message(alignment).starts_with("Not sure these line up: one end matched"));
    // Not safe once a check failed, or a window matched at another offset.
    ASSERT_FALSE(alignment.checks.empty());
    ASSERT_FALSE(alignment.windows.empty());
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

TEST(ContentAlignment, AlignmentReadsDecodeOnTheGpuByTheirSize) {
    const auto hevc = [](int width, int height, const char* pix_fmt) {
        auto video = test::video(width, height);
        video.codec_name = "hevc";
        video.pix_fmt = pix_fmt;
        return video;
    };
    const VideoInfo large = hevc(3840, 2160, "yuv420p10le");
    const VideoInfo hd = hevc(1280, 720, "yuv420p10le");
    const VideoInfo small = hevc(854, 480, "yuv420p");

    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv", "d3d11va"};
    const AlignmentDecoders both = alignment_decoders(pc, GpuVendor::nvidia, hd, large);
    EXPECT_EQ(both.reference, "cuda");
    EXPECT_EQ(both.test, "cuda");
    const AlignmentDecoders intel = alignment_decoders(pc, GpuVendor::intel, large, small);
    EXPECT_EQ(intel.reference, "qsv");
    EXPECT_EQ(intel.test, std::nullopt);
    EXPECT_EQ(alignment_decoders(pc, GpuVendor::intel, hd, hd).reference, std::nullopt);

    const AlignmentDecoders amd = alignment_decoders(pc, GpuVendor::amd, small, hd);
    EXPECT_FALSE(amd.reference);
    EXPECT_EQ(amd.test, "d3d11va");

    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.profiles["videotoolbox"].codecs = std::set<std::string>{"h264", "hevc"};
    const AlignmentDecoders apple = alignment_decoders(mac, GpuVendor::automatic, large, small);
    EXPECT_EQ(apple.reference, "videotoolbox");
    EXPECT_EQ(apple.test, "videotoolbox");

    auto scaled = large;
    scaled.scaled_to = std::pair{1920, 1080};
    EXPECT_FALSE(alignment_decoders(mac, GpuVendor::automatic, scaled, small).reference);
}

TEST(ContentAlignment, OneLinearReadRestoresWindowOrderAndKeepsTheBackupBeforeEof) {
    const test::Folder folder;
    const test::ScopedVariable no_seeks{"VML_RANGE_SEEK", "0"};
    auto video = video_of(32.4);  // Estimated end 324, actual end 322.
    video.path = folder / "windows.mkv";
    video.pix_fmt = "yuv420p";
    video.color_range = "pc";
    video.scaled_to = std::pair{320, 180};  // A size change requires the FFmpeg reader.
    const auto reader = video_fingerprints(VML_TEST_CHILD, VML_TEST_CHILD, video, video, {}, {});
    const auto got = reader(AlignSide::test, {{320, 4, 3}, {2, 2}, {319, 2}, {3, 3}}, 1, 1, {}, {}, {});
    ASSERT_EQ(got.size(), 4u);
    // The child emits the frame number modulo 256. Only the first request crosses EOF.
    const auto check = [](const Fingerprints& block, long long first, std::vector<std::uint8_t> levels, bool eof) {
        SCOPED_TRACE(first);
        EXPECT_EQ(block.first, first);
        EXPECT_EQ(block.luma, levels);
        EXPECT_EQ(block.reached_end, eof);
    };
    check(got[0], 320, {64, 65}, true);
    check(got[1], 2, {2, 3}, false);
    check(got[2], 319, {63, 64}, false);
    check(got[3], 3, {3, 4, 5}, false);

    // With whole reads disabled a deep window can only come from the cache.
    const auto cached =
        video_fingerprints(VML_TEST_CHILD, VML_TEST_CHILD, video, video, {}, CropBox{300, 160, 8, 4}, false);
    const std::vector<FrameSpan> tail{{317, 2}, {320, 4}};
    const auto kept = cached(AlignSide::reference, tail, 1, 1, {}, {}, {});
    ASSERT_EQ(kept.size(), 2u);
    check(kept[0], 317, {61, 62}, false);
    check(kept[1], 320, {64, 65}, true);
    EXPECT_THROW(cached(AlignSide::test, tail, 1, 1, {}, {}, {}), WholeReadNeeded);
}

TEST(ContentAlignment, PrintsAreTheMeansOfSmallPictures) {
    using namespace alignment_parts;
    const ReadSize size = read_size(2, 1);
    ASSERT_EQ(size.width, 8);
    ASSERT_EQ(size.height, 4);
    EXPECT_EQ(read_size(640, 268).box, 1);  // the PSNR checks' pictures: as they are
    // The left box 16 and 235 in turn, limited range's black and white; the right one all white
    const auto picture = [](int depth) {
        std::vector<std::uint8_t> samples;
        for (int i = 0; i < 8 * 4; ++i) {
            const int level = (i % 8 < 4 && i % 2 == 0 ? 16 : 235) << (depth - 8);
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
    ASSERT_EQ(got.size(), 2U);
    EXPECT_EQ(got[0].first, 5);
    EXPECT_EQ(got[0].luma, (std::vector<std::uint8_t>{128, 255}));
    EXPECT_FALSE(got[0].reached_end);
    EXPECT_EQ(got[1].first, 9);
    EXPECT_EQ(got[1].luma, (std::vector<std::uint8_t>{128, 255, 126, 235}));
    EXPECT_TRUE(got[1].reached_end);

    // Once the reader has enough pictures it can stop before EOF.
    RunPrints early({{5, 8}}, size, [](const Fingerprints& block) { return block.count() == 1; }, {});
    early.add(picture(12), 12, true);
    EXPECT_TRUE(early.stopped());
    EXPECT_FALSE(early.wants());
    EXPECT_EQ(early.count(), 1);
    const auto stopped = early.take(false);
    ASSERT_EQ(stopped.size(), 1U);
    EXPECT_EQ(stopped.front().luma, got.front().luma);
    EXPECT_FALSE(stopped.front().reached_end);
}

TEST(ContentAlignment, PsnrOfTheSamePicturesIsAHundred) {
    const Fingerprints prints = read(film(0, 50), 0, 50, 16, 9, nullptr);
    EXPECT_EQ(luma_psnr(prints, prints, 10, 10, 0).value_or(0), 100.0);
    EXPECT_LT(luma_psnr(prints, prints, 10, 10, 1).value_or(100), 20.0);
    EXPECT_FALSE(luma_psnr(prints, prints, 10, 10, 500));
}

TEST(ContentAlignment, OnlyPairsWhoseLengthsAloneDifferAreChecked) {
    const VideoInfo reference = video_of(40.0);
    EXPECT_TRUE(needs_alignment_check(reference, video_of(39.0), ComparedRange{}, false));
    EXPECT_FALSE(lengths_alone_differ(reference, video_of(40.05)));  // the same length, as durations_match says
    VideoInfo other_rate = video_of(39.0);
    other_rate.fps = other_rate.nominal_fps = other_rate.average_fps = 25.0;
    EXPECT_FALSE(lengths_alone_differ(reference, other_rate));  // its rate is the answer, not an alignment
    EXPECT_FALSE(lengths_alone_differ(reference, video_of(0)));
    EXPECT_THROW(align({}, film(0, 1)), std::runtime_error);
    EXPECT_THROW(align(film(0, 1), {}), std::runtime_error);
    // A range of the user's own, or a resolution test, is not checked.
    EXPECT_FALSE(needs_alignment_check(reference, video_of(39.0), ComparedRange{0, 20, RangeUnit::seconds}, false));
    EXPECT_FALSE(needs_alignment_check(reference, video_of(39.0), ComparedRange{}, true));
    EXPECT_EQ(alignment_check_note(reference, video_of(39.0)),
              "Its length (0:00:39.000) differs from the reference's (0:00:40.000): checking how they line up, by "
              "their content.");
}

TEST(ContentAlignment, CacheKeyIncludesCropsAndMatchingThresholdsButIgnoresReadStrategy) {
    AlignmentOptions own;
    const auto key = alignment_key("aaa", "bbb", CropChoice(), own);
    EXPECT_EQ(key, "e267bc12f115e584a6d86f57228ea9efffb2b7f48683cbcd9906de30bb133f1e");
    own.whole_read_seconds = 0;
    EXPECT_EQ(alignment_key("aaa", "bbb", CropChoice(), own), key);

    // Distinct values catch swapped thresholds and fields missing from the cache key.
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

// A failed start must cancel the end reader without cancelling the entire run.
TEST(ContentAlignment, StartFailureCancelsOnlyTheEndRead) {
    std::promise<CancelToken> reading;
    auto end = reading.get_future();
    const FingerprintSpansReader reader = [&](AlignSide side, const auto& spans, int, int, const auto&, const auto&,
                                              const CancelToken& cancel) -> std::vector<Fingerprints> {
        if (side == AlignSide::test && spans.front().first == 0) {
            // The timeout protects against a missing reader, never measures speed.
            EXPECT_EQ(end.wait_for(std::chrono::seconds(30)), std::future_status::ready);
            throw std::runtime_error("start failed");
        }
        reading.set_value(cancel);
        throw std::logic_error("end failed");
    };
    AlignmentOptions options = small_options();
    options.whole_read_seconds = 0;
    const CancelToken run;
    try {
        align_with(reader, fps, 400, 390, 32, 18, options, run);
        FAIL() << "start failure was ignored";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "start failed");
    }
    ASSERT_EQ(end.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_TRUE(end.get().cancelled_itself());
    EXPECT_FALSE(run.cancelled());
}

TEST(ContentAlignment, WholeReadsGiveTheSameAlignmentAsTheWindowsOwnReads) {
    const auto check = [](const char* name, const Video& reference, const Video& test, long long center = 0) {
        SCOPED_TRACE(name);
        std::array<std::atomic<int>, 2> fingerprint_reads{};  // the reference's, the test's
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
        for (auto& reads : fingerprint_reads) {
            reads = 0;
        }
        EXPECT_EQ(aligned(1000), own_reads);
        // Each video read once at the fingerprints' size.
        for (const auto& reads : fingerprint_reads) {
            EXPECT_EQ(reads.load(), 1) << own_reads;
        }
    };
    const Video source = film(0, 400);
    check("delayed", source, join({repeat(-1, 7), source}));
    check("drift", source, join({film(0, 200), film(205, 195)}));
    check("sample", film(0, 1000), film(600, 300), -593);
}

// Fixed noise changes the test's PSNR independently of the matching frame numbers.
// Dimming a scene lowers contrast on both sides, as in a fade.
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

TEST(ContentAlignment, AGrainyMasterRequiresAgreementAtDistinctWindows) {
    const Video source = film(0, 1200);
    const auto alignment = align_other_master(source, join({film(5000, 12), source}), 70);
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
    EXPECT_TRUE(compares_masters(alignment));

    const auto drift = align_other_master(source, join({film(0, 600), film(612, 588)}), 70);
    EXPECT_EQ(drift.outcome, Alignment::Outcome::drift) << alignment_message(drift);
    EXPECT_EQ(drift.end_offset, -12);

    // Only the 25% and 75% windows contain motion. Revisiting them cannot supply a third vote.
    const Video sparse = join({repeat(-1, 240), film(240, 320), repeat(-1, 100), film(660, 340), repeat(-1, 200)});
    const auto uncertain = align_other_master(sparse, join({repeat(-1, 12), sparse}), 70);
    std::set<long long> trusted_at;
    for (const auto& match : uncertain.windows) {
        if (match.verdict == WindowMatch::Verdict::trusted) {
            trusted_at.insert(match.test_first);
        }
    }
    ASSERT_EQ(trusted_at.size(), 2U);
    for (const auto& check : uncertain.checks) {
        EXPECT_FALSE(check.by_agreement) << check.place << " at " << check.psnr << " dB";
    }
    EXPECT_EQ(uncertain.outcome, Alignment::Outcome::uncertain) << alignment_message(uncertain);
}

TEST(ContentAlignment, FadesAndDamagedFramesRemainInTheScoredPictures) {
    const Video source = film(0, 1200);
    const auto fade = align_other_master(source, join({film(5000, 12), source}), 20,
                                         [](long long frame) { return frame >= 20 && frame < 30; });
    ASSERT_EQ(fade.outcome, Alignment::Outcome::offset) << alignment_message(fade);
    ASSERT_FALSE(fade.checks.empty());
    for (const auto& check : fade.checks) {
        EXPECT_TRUE(check.passed && !check.by_agreement) << check.place;
    }
    EXPECT_LE(fade.head_frames, 12);
    EXPECT_EQ(fade.common_frames, 1200);

    const auto damaged = align(film(0, 400), join({film(0, 30), film(5030, 4), film(34, 356)}));
    ASSERT_EQ(damaged.outcome, Alignment::Outcome::aligned) << alignment_message(damaged);
    EXPECT_EQ(damaged.head_frames, 0);
    EXPECT_EQ(damaged.common_frames, 390);
}

TEST(ContentAlignment, AnIntroBeforeATrimIsExcludedEvenWithALaterDrop) {
    const auto check = [](const char* name, const Video& source, const Video& test) {
        SCOPED_TRACE(name);
        const auto result = align(source, test);
        ASSERT_EQ(result.outcome, Alignment::Outcome::offset) << alignment_message(result);
        EXPECT_EQ(result.offset, -12);
        EXPECT_EQ(result.head_frames, 6);
        expect_matching_pictures(source, test, result);
        if (source.size() == 400) {
            EXPECT_EQ(aligned_range(result, video_of(40), video_of(38.8)), (ComparedRange{18, 400, RangeUnit::frames}));
            EXPECT_TRUE(alignment_message(result).starts_with("Its opening, up to ")) << alignment_message(result);
        }
    };
    check("moving card", film(0, 400), join({film(5000, 6), film(18, 382)}));
    check("still card", film(0, 400), join({repeat(-2, 6), film(18, 382)}));
    check("missing frame near end", film(0, 3000), join({film(5000, 6), film(18, 2832), film(2851, 149)}));
}

// Both versions start with the same logo. The test adds a 15-frame card before the film.
struct Opening {
    Video logo = film(9000, 100);
    Video card = film(7000, 15);
    Video reference(const Video& body) const { return join({logo, body}); }
    Video test(const Video& body) const { return join({logo, card, body}); }

    Alignment check_card(const Video& original, const Video& edited) const {
        const Video source = reference(original);
        const Video encode = test(edited);
        const auto result = align(source, encode);
        EXPECT_EQ(result.outcome, Alignment::Outcome::offset) << alignment_message(result);
        EXPECT_EQ(result.offset, 15);
        expect_matching_pictures(source, encode, result);
        return result;
    }
};

TEST(ContentAlignment, StudioCardIsExcludedEvenWhenTheLogoRepeatsOrTheFilmIsLong) {
    const Opening intro;
    const Video body = film(0, 3000);
    const auto alignment = intro.check_card(body, body);
    EXPECT_GE(alignment.head_frames, 115);  // past the card
    EXPECT_LE(alignment.head_frames, 310);  // within the first tenth
    const std::optional<ComparedRange> range = aligned_range(alignment, video_of(310.0), video_of(311.5));
    ASSERT_TRUE(range);
    EXPECT_EQ(range->start, alignment.head_frames - 15);  // the reference's frame beside the test's first scored
    EXPECT_EQ(range->end, 3100);
    EXPECT_TRUE(alignment_message(alignment).starts_with("Its opening, up to "))
        << alignment_message(alignment);

    const Opening repeating{loop(9000, 20)};
    const Video short_film = film(0, 1200);
    const auto repeated = repeating.check_card(short_film, short_film);
    EXPECT_EQ(repeated.head_frames, 35);
    EXPECT_TRUE(alignment_message(repeated).starts_with("Its opening, up to 0:00:03.5,"));

    // Locate the cut within two windows even in a 50-minute film.
    const Video feature = film(0, 30000);
    const auto longer = intro.check_card(feature, feature);
    EXPECT_GE(longer.head_frames, 115);
    EXPECT_LE(longer.head_frames, 115 + 2 * 40);
}

TEST(ContentAlignment, DifferentMasterAndOpeningBothSurviveReload) {
    const Opening intro;
    const Video body = film(0, 3000);
    const auto result = align_other_master(intro.reference(body), intro.test(body), 70);
    ASSERT_EQ(result.outcome, Alignment::Outcome::offset) << alignment_message(result);
    ASSERT_TRUE(std::ranges::any_of(result.checks, &AlignmentCheck::by_agreement));
    EXPECT_NE(alignment_message(result).find("another release"), std::string::npos);
    expect_round_trip(result);
}

TEST(ContentAlignment, CompensatingEditsMustNotPairDifferentFrames) {
    const auto early = join({film(0, 25), repeat(-1, 3), film(25, 137), repeat(162, 8),
                             film(162, 2733), film(60000, 9), film(2895, 273)});
    const auto late = join({film(0, 24), repeat(-1, 9), film(24, 823), repeat(-1, 10),
                            film(847, 15), repeat(-1, 7), film(862, 52)});
    const auto check = [](const char* name, const Video& reference, const Video& test) {
        SCOPED_TRACE(name);
        const auto result = align(reference, test, small_options(6));
        EXPECT_FALSE(compares_masters(result)) << alignment_message(result);
        expect_matching_pictures(reference, test, result, false);
    };
    check("held frames near the start", film(0, 3168), early);
    check("black inserted near the end", film(0, 914), late);
}

TEST(ContentAlignment, OnlyMatchingPicturesAreScoredAcrossLongIntrosAndCredits) {
    const Opening intro;
    const Video body = film(0, 3000);
    const Video source = intro.reference(body);
    const auto check = [](const char* name, const Video& reference, const Video& test, bool required) {
        SCOPED_TRACE(name);
        const auto result = align(reference, test);
        expect_matching_pictures(reference, test, result, required);
        if (required) {
            EXPECT_GE(result.head_frames, 100);
        }
    };
    check("different intros of equal length", join({source, film(8000, 20)}), join({film(7000, 100), body}), true);
    check("longer intro", source, join({film(7000, 115), body}), true);
    check("different credits", join({body, intro.logo}), join({body, film(7000, 80)}), false);
    check("both changed", join({source, film(9500, 100)}), join({intro.test(body), film(7500, 80)}), false);
}

TEST(ContentAlignment, ADropNearTheEndExcludesTheEndingWithOrWithoutACard) {
    const Video body = film(0, 3000);
    const Video missing = join({film(0, 2850), film(2851, 149)});
    const auto alignment = align(body, missing);
    expect_matching_pictures(body, missing, alignment);
    ASSERT_EQ(alignment.outcome, Alignment::Outcome::aligned) << alignment_message(alignment);
    EXPECT_GE(alignment.tail_frames, 149);
    EXPECT_LE(alignment.tail_frames, 300);
    const std::optional<ComparedRange> range = aligned_range(alignment, video_of(300.0), video_of(299.9));
    ASSERT_TRUE(range);
    EXPECT_EQ(range->start, 0);
    EXPECT_LE(range->end, 2850);  // no frame past the drop
    EXPECT_FALSE(common_length_range(alignment, video_of(300.0), video_of(299.9)));
    EXPECT_TRUE(alignment_message(alignment).starts_with("Its ending, from ")) << alignment_message(alignment);

    const Opening intro;
    const auto both = intro.check_card(body, missing);
    EXPECT_GE(both.head_frames, 115);
    EXPECT_LE(both.head_frames, 310);
    EXPECT_GE(both.tail_frames, 149);
    EXPECT_LE(both.tail_frames, 300);
}

TEST(ContentAlignment, ABlackSceneDoesNotHideAStudioCard) {
    const Opening intro;
    // The blackout covers the first midpoint used to narrow the opening.
    const Video middle = join({film(0, 1385), repeat(-1, 100), film(1485, 1515)});
    const auto dark = align(intro.reference(middle), intro.test(middle));
    EXPECT_EQ(dark.outcome, Alignment::Outcome::offset) << alignment_message(dark);
    EXPECT_GT(dark.head_frames, 0);

    // Black covers the end, 90% and 75% windows. A middle check must confirm the offset.
    const Video ending = join({film(0, 3000), repeat(-1, 1300)});
    const auto result = align(intro.reference(ending), intro.test(ending));
    ASSERT_EQ(result.outcome, Alignment::Outcome::offset) << alignment_message(result);
    EXPECT_EQ(result.offset, 15);
    EXPECT_TRUE(std::ranges::any_of(result.checks, [&](const AlignmentCheck& check) {
        return check.offset == result.offset && check.passed;
    })) << alignment_message(result);
}

TEST(ContentAlignment, DarkEndsStopTheSearchAfterOneWindowEach) {
    const Video video = join({repeat(-1, 400), film(0, 3200), repeat(-1, 400)});
    std::atomic<int> reads{0};
    const auto count = [&](AlignSide, const Video&, long long, const Fingerprints&) { ++reads; };
    const auto result = align(video, video, small_options(), {}, count);
    ASSERT_EQ(result.outcome, Alignment::Outcome::aligned) << alignment_message(result);
    EXPECT_EQ(result.head_frames, 0);
    EXPECT_EQ(result.tail_frames, 0);
    EXPECT_LE(reads.load(), 40);
}

}  // namespace
}  // namespace vml
