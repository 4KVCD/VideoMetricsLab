// A results JSON's frame_sync (frame_pairing.h): every result says how its
// frames were paired, in a status and a note in plain words.
#include "vml/frame_pairing.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

namespace vml {
namespace {

// Two 10 s videos at 24 fps (240 frames each by their length), with PSNR
// scored on their first `pairs` frames.
ComparisonResult scored(int pairs) {
    ComparisonResult result;
    for (VideoInfo* video : {&result.source_info, &result.distorted_info}) {
        video->duration = 10.0;
        video->fps = 24.0;
    }
    FrameMetricResult psnr{"psnr", std::vector<int>(static_cast<std::size_t>(pairs)), {}, {}, {}};
    std::iota(psnr.frame.begin(), psnr.frame.end(), 0);
    psnr.time.assign(psnr.frame.size(), 0.0);
    psnr.values.assign(psnr.frame.size(), 40.0F);
    result.metric_results.add(std::move(psnr));
    return result;
}

TEST(FramePairing, EveryResultSaysHowItsFramesWerePairedAndWhatThatMeans) {
    const auto status = [](const ComparisonResult& result) {
        return frame_pairing_json(result).at("status").get<std::string>();
    };
    const auto note = [](const ComparisonResult& result) {
        return frame_pairing_json(result).at("note").get<std::string>();
    };
    EXPECT_EQ(status(scored(240)), "no_mismatch_seen");
    EXPECT_EQ(status(scored(239)), "no_mismatch_seen");  // a duration's rounding
    EXPECT_EQ(status(scored(120)), "not_checked");       // a range: no FramesShort was made
    ComparisonResult resolution_test = scored(240);
    resolution_test.resample_target = ResampleTarget{};
    EXPECT_EQ(status(resolution_test), "not_checked");

    ComparisonResult short_of = scored(235);
    short_of.frames_short = FramesShort{235, 240};
    EXPECT_EQ(status(short_of), "may_be_out_of_sync");
    EXPECT_NE(note(short_of).find("--frame-counts on"), std::string::npos);  // how to tell
    short_of.frames_short = FramesShort{235, 240, 235, 240};
    EXPECT_EQ(status(short_of), "out_of_sync");
    EXPECT_EQ(frame_pairing_json(short_of).at("test_frames"), 240);
    short_of.frames_short = FramesShort{235, 240, 235, 235};
    EXPECT_EQ(status(short_of), "in_sync");
    EXPECT_EQ(frames_short_text(*short_of.frames_short), "");  // no command-line note
}

// A damaged file whose decoder gave no picture for some frames: 187 pairs
// where both videos have 240 frames. Equal counts do not make them in step
// when the pairs fall short of them (a verdict saved so by v3.0 is read so
// too), and the note says why.
TEST(FramePairing, FewerPairsThanBothVideosHaveFramesAreOutOfStep) {
    ComparisonResult damaged = scored(187);
    damaged.frames_short = FramesShort{187, 240, 240, 240, 240, 240};
    EXPECT_TRUE(damaged.frames_short->undecoded());
    EXPECT_FALSE(damaged.frames_short->in_step());
    EXPECT_EQ(frame_pairing_json(damaged).at("status"), "out_of_sync");
    EXPECT_NE(frames_short_note(*damaged.frames_short).find("No picture could be decoded"), std::string::npos);
    // A frame's rounding still in step; a pair more than the counts (subsampled) too.
    EXPECT_TRUE((FramesShort{239, 240, 240, 240, 240, 240}).in_step());
    EXPECT_TRUE((FramesShort{250, 240, 240, 240, 240, 240}).in_step());
    // One frame scored of 48 at a step of 60: it reaches past the end, so
    // nothing is short (not "only 1 frames were compared").
    ComparisonResult one = scored(1);
    for (VideoInfo* video : {&one.source_info, &one.distorted_info}) {
        video->duration = 2.0;
    }
    EXPECT_EQ(frames_short_of_lengths(one, true, 60), std::nullopt);
    EXPECT_TRUE(frames_short_of_lengths(one, true, 1));
    EXPECT_EQ(frame_pairing_json(one).at("note"), "Not checked: only one frame was scored.");
}

// #303's case: two videos that keep the same gaps (200 frames in a length of
// 240) are confirmed in step by their counts, which are far below the length
// but are what the check is for. A count far above it (an interlaced video's
// fields) is refused, kept as refused so it is not read again at each run,
// and the note does not ask for counting, which ran.
TEST(FramePairing, CountsBelowTheLengthConfirmAndCountsFarAboveItAreRefused) {
    const ComparisonResult gaps = scored(200);
    const std::optional<FramesShort> short_of = frames_short_of_lengths(gaps, true, 1);
    ASSERT_TRUE(short_of);
    const auto counting = [](long long reference, long long test) {
        return [reference, test](const VideoInfo& video) -> std::optional<long long> {
            return video.path == "reference.mkv" ? reference : test;
        };
    };
    VideoInfo reference = gaps.source_info;
    reference.path = "reference.mkv";
    const FramesShort same_gaps = count_frames_short(*short_of, reference, gaps.distorted_info, counting(200, 200));
    EXPECT_TRUE(same_gaps.in_step());
    EXPECT_FALSE(same_gaps.counts_refused);
    const FramesShort filled = count_frames_short(*short_of, reference, gaps.distorted_info, counting(200, 240));
    EXPECT_TRUE(filled.counted());
    EXPECT_FALSE(filled.in_step());
    const FramesShort fields = count_frames_short(*short_of, reference, gaps.distorted_info, counting(200, 480));
    EXPECT_FALSE(fields.counted());
    EXPECT_TRUE(fields.counts_refused);
    EXPECT_FALSE(fields.to_count());
    EXPECT_EQ(frames_short_note(fields).find("--frame-counts"), std::string::npos);
    EXPECT_NE(frames_short_note(fields).find("far above"), std::string::npos);
    // No packet found is no count: left to count again, not refused (and saved so for good).
    const FramesShort none = count_frames_short(*short_of, reference, gaps.distorted_info, counting(200, 0));
    EXPECT_FALSE(none.counted());
    EXPECT_FALSE(none.counts_refused);
    EXPECT_TRUE(none.to_count());
}

// A range keeps whole-video frame numbers, so a range from the middle to
// the end reaches the videos' length: it is still only part of them, and
// its pairs are those from the range's start.
TEST(FramePairing, ARangeToTheEndIsNotCheckedAndCountsOnlyItsOwnPairs) {
    ComparisonResult range = scored(120);
    FrameMetricResult psnr = *range.metric_results.frame("psnr");
    for (int& frame : psnr.frame) {
        frame += 120;  // frames 120 to 239 of 240
    }
    psnr.provenance.parameters["range_frames"] = "[120, null]";
    range.metric_results = MetricResultSet();
    range.metric_results.add(std::move(psnr));
    const nlohmann::ordered_json sync = frame_pairing_json(range);
    EXPECT_EQ(sync.at("status"), "not_checked");
    EXPECT_EQ(sync.at("compared_pairs"), 120);

    FrameMetricResult sampled = *range.metric_results.frame("psnr");
    sampled.frame = {120, 123, 126};
    sampled.time = {5.0, 5.125, 5.25};
    sampled.values.resize(3);
    sampled.provenance.parameters["range_frames"] = "[120,128]";
    range.metric_results.add(std::move(sampled));
    EXPECT_EQ(frame_pairing_json(range).at("compared_pairs"), 8);
}

// The pairs always end with the video that has fewer frames, so of two
// videos of different lengths, in step or not depends on which lacks more of
// its length's frames. A reference with a remux's gaps (2,390 frames, length
// 2,398) and a test that keeps them but ends 2 frames early (2,388, length
// 2,396: whole runs allow 0.1 s) are in step; a test at a constant rate that
// fills the gaps (2,396) is not, nor one that lacks a frame more.
TEST(FramePairing, VideosOfDifferentLengthsAreInStepWhenTheOneWithFewerFramesLacksNoMore) {
    const auto short_of = [](long long source, long long source_length, long long test, long long test_length) {
        const long long pairs = std::min(source, test);
        return FramesShort{pairs, std::min(source_length, test_length), source, test, source_length, test_length};
    };
    const FramesShort keeps_the_gaps = short_of(2390, 2398, 2388, 2396);
    EXPECT_TRUE(keeps_the_gaps.in_step());
    EXPECT_EQ(frames_short_note(keeps_the_gaps).find("same length"), std::string::npos);
    EXPECT_TRUE(short_of(2388, 2396, 2390, 2398).in_step());   // the other way round
    EXPECT_FALSE(short_of(2390, 2398, 2396, 2396).in_step());  // the gaps filled
    const FramesShort lacks_more = short_of(2390, 2398, 2387, 2396);
    EXPECT_FALSE(lacks_more.in_step());
    EXPECT_EQ(frames_short_note(lacks_more).find("same length"), std::string::npos);
    // A verdict saved before the lengths were kept: judged as of one length.
    EXPECT_FALSE((FramesShort{2388, 2396, 2390, 2388}).in_step());
}

// A run's test videos each ask for the reference's count beside their own:
// with "read entire files", a whole film read once per test video. Counted
// once per file, the answer kept for each.
TEST(FramePairing, ARunCountsEachFileOnce) {
    std::mutex mutex;
    std::map<std::string, int> asked;
    const FrameCounter count = counting_each_file_once([&](const VideoInfo& video) -> std::optional<long long> {
        const std::lock_guard lock(mutex);
        ++asked[video.path.string()];
        return 240;
    });
    const ComparisonResult result = scored(200);
    const std::optional<FramesShort> short_of = frames_short_of_lengths(result, true, 1);
    ASSERT_TRUE(short_of);
    VideoInfo reference = result.source_info;
    reference.path = "reference.mkv";
    for (const char* name : {"a.mkv", "b.mkv", "c.mkv"}) {
        VideoInfo test = result.distorted_info;
        test.path = name;
        EXPECT_TRUE(count_frames_short(*short_of, reference, test, count).counted());
    }
    EXPECT_EQ(asked, (std::map<std::string, int>{{"a.mkv", 1}, {"b.mkv", 1}, {"c.mkv", 1}, {"reference.mkv", 1}}));
}

}  // namespace
}  // namespace vml
