// A range's frames (frame_range.h): its seconds counted as CVVDP counts
// them, the frames decoded around them for the metrics that look around, a
// subsampled run's first frame on its grid.
#include "vml/frame_range.h"

#include <gtest/gtest.h>

#include <cmath>

#include <nlohmann/json.hpp>

#include "vml/analysis_request.h"
#include "vml/geometry.h"
#include "vml/options.h"
#include "vml/run_json.h"

namespace vml {
namespace {

// Second 1001 at 24000/1001 fps starts at frame 24000 exactly, where the
// division in doubles may round either way: the range's first frame is the
// first frame CVVDP counts in that second, whatever the rounding.
TEST(FrameRange, ItsSecondsAreCvvdpsAtTheirEdges) {
    const double ntsc_film = 24000.0 / 1001.0;
    for (const double fps : {ntsc_film, 24.0, 25.0, 30000.0 / 1001.0, 60.0, 0.5, 3.0}) {
        for (const long long second : {1LL, 2LL, 59LL, 1001LL, 6000LL}) {
            const long long first = first_frame_of_second(second, fps);
            EXPECT_GE(second_of_frame(first, fps), second) << fps << " fps, second " << second;
            EXPECT_LT(second_of_frame(first - 1, fps), second) << fps << " fps, second " << second;
        }
    }
    EXPECT_EQ(first_frame_of_second(0, ntsc_film), 0);
    EXPECT_EQ(first_frame_of_second(10, 24.0), 240);
    EXPECT_EQ(first_frame_of_second(3, 0.5), 2);  // frame 2 is at 4 s: second 3 has none of its own
}

// The end of the ranges that reach a video's last frame: a 300-frame encode
// at 24000/1001 (12.5 s) ends in second 12, so 13; 288 frames (12.012 s)
// end in second 11, so 12. A second before it has a frame of the video, it
// none.
TEST(FrameRange, EndsAtTheSecondAfterTheLastFrames) {
    const double ntsc_film = 24000.0 / 1001.0;
    EXPECT_EQ(end_second_of(300, ntsc_film), 13);
    EXPECT_EQ(end_second_of(288, ntsc_film), 12);
    EXPECT_EQ(end_second_of(288, 24.0), 12);
    EXPECT_EQ(end_second_of(289, 24.0), 13);
    EXPECT_EQ(end_second_of(0, 24.0), 0);
    for (const double fps : {ntsc_film, 24.0, 0.5}) {
        for (const long long frames : {1LL, 287LL, 288LL, 300LL, 1441LL}) {
            const long long end = end_second_of(frames, fps);
            EXPECT_LT(first_frame_of_second(end - 1, fps), frames) << fps << " fps, " << frames << " frames";
            EXPECT_GE(first_frame_of_second(end, fps), frames) << fps << " fps, " << frames << " frames";
        }
    }
}

// The whole video; a range at 24 fps with and without the metrics that look
// around; the warm-up at 4 frames at least below 4 fps; subsampled.
TEST(FrameRange, AScoresRangeFramesGiveTheSecondsTheyCameFrom) {
    const double ntsc = 24000.0 / 1001.0;
    MetricProvenance provenance;
    EXPECT_EQ(scored_seconds(provenance, ntsc), std::nullopt);  // the whole videos
    for (const auto& [first, end] : {std::pair<long long, long long>{0, 13}, {20, 30}, {3599, 3600}}) {
        mark_range(provenance, frame_range(first, end, ntsc, 1, false));
        EXPECT_EQ(scored_seconds(provenance, ntsc), std::pair(first, end));
    }
    mark_range(provenance, frame_range(40, 0, ntsc, 1, false));  // to the end
    EXPECT_EQ(scored_seconds(provenance, ntsc), std::pair(40LL, 0LL));
    // A video that ended within the range's last second: the range's end.
    mark_range(provenance, frame_range(0, 13, ntsc, 1, false), 300);
    EXPECT_EQ(scored_seconds(provenance, ntsc), std::pair(0LL, 13LL));
}

TEST(FrameRange, DecodesTheFramesItsMetricsLookAt) {
    EXPECT_TRUE(frame_range(0, 0, 24.0, 1, true).whole());
    EXPECT_EQ(frame_range(0, 0, 24.0, 1, true), (FrameRange{0, std::nullopt, 0, std::nullopt}));
    EXPECT_EQ(frame_range(0, 30, 24.0, 1, true), (FrameRange{0, 720, 0, 721}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 1, true), (FrameRange{240, 720, 216, 721}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 1, false), (FrameRange{240, 720, 240, 720}));
    EXPECT_EQ(frame_range(10, 0, 24.0, 1, true), (FrameRange{240, std::nullopt, 216, std::nullopt}));
    EXPECT_EQ(frame_range(10, 30, 3.0, 1, true), (FrameRange{30, 90, 26, 91}));
    EXPECT_EQ(frame_range(1, 2, 1.0, 1, true), (FrameRange{1, 2, 0, 3}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 5, true), (FrameRange{240, 720, 215, 721}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 7, false), (FrameRange{240, 720, 238, 720}));
}

// cvvdp_seconds of two videos of `frames` frames, without leads.
ComparedRange cvvdp_seconds_of(const ComparedRange& range, double fps, long long frames) {
    return cvvdp_seconds(range, fps, frames, frames, {});
}

// A range of frames compares exactly its frames, decoding a second before
// for the metrics that look back; CVVDP, which scores whole seconds, takes
// the nearest ones: at least one, and none past the shorter video's end.
TEST(FrameRange, ARangeOfFramesIsExactAndCvvdpsTheNearestSeconds) {
    const ComparedRange frames{100, 220, RangeUnit::frames};  // frames 100 to 219
    EXPECT_EQ(compared_frames(frames, 50.0), std::pair(100LL, std::optional(220LL)));
    EXPECT_EQ(compared_frames(ComparedRange{100, 0, RangeUnit::frames}, 50.0),
              std::pair(100LL, std::optional<long long>()));
    EXPECT_EQ(compared_frames(ComparedRange{2, 4, RangeUnit::seconds}, 50.0), std::pair(100LL, std::optional(200LL)));
    EXPECT_EQ(frame_range(frames, 50.0, 1, true), (FrameRange{100, 220, 50, 221}));
    EXPECT_EQ(frame_range(frames, 50.0, 1, false), (FrameRange{100, 220, 100, 220}));

    EXPECT_EQ(cvvdp_seconds_of(frames, 50.0, 500), (ComparedRange{2, 4, RangeUnit::seconds}));  // 2.0 to 4.4 s
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{100, 110, RangeUnit::frames}, 50.0, 500),
              (ComparedRange{2, 3, RangeUnit::seconds}));
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{0, 10, RangeUnit::frames}, 50.0, 500),
              (ComparedRange{0, 1, RangeUnit::seconds}));
    // Under a second, rounded to no second: the second with its middle frame.
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{12, 24, RangeUnit::frames}, 24.0, 480),
              (ComparedRange{0, 1, RangeUnit::seconds}));
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{400, 0, RangeUnit::frames}, 50.0, 500),
              (ComparedRange{8, 0, RangeUnit::seconds}));
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{400, 500, RangeUnit::frames}, 50.0, 450),
              (ComparedRange{8, 9, RangeUnit::seconds}));
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{490, 500, RangeUnit::frames}, 50.0, 450),
              (ComparedRange{8, 9, RangeUnit::seconds}));
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{0, 0, RangeUnit::frames}, 50.0, 500), ComparedRange{});
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{3, 7, RangeUnit::seconds}, 50.0, 500),
              (ComparedRange{3, 7, RangeUnit::seconds}));
    // At 30000/1001, frame 45 is 1.5015 s in and frame 44 1.468 s.
    const double ntsc = 30000.0 / 1001.0;
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{45, 300, RangeUnit::frames}, ntsc, 900),
              (ComparedRange{2, 10, RangeUnit::seconds}));
    EXPECT_EQ(cvvdp_seconds_of(ComparedRange{44, 300, RangeUnit::frames}, ntsc, 900),
              (ComparedRange{1, 10, RangeUnit::seconds}));
}

// A frame whose time is a whole millisecond is the frame at that time, at
// any rate: at 24000/1001, frame 120 is at exactly 5.005 s (frames 24k at
// 1001k ms), which doubles once put a hair before it, on frame 121.
TEST(FrameRange, AFrameAtAWholeMillisecondIsTheFrameAtThatTime) {
    const double film = 24000.0 / 1001.0;
    EXPECT_EQ(in_frames_at(ComparedRange{5005, 0, RangeUnit::milliseconds}, film),
              (ComparedRange{120, 0, RangeUnit::frames}));
    for (long long k = 1; k < 200000 / 24; ++k) {
        ASSERT_EQ(in_frames_at(ComparedRange{1001 * k, 0, RangeUnit::milliseconds}, film).start, 24 * k) << k;
    }
    for (const double fps : {30000.0 / 1001.0, 60000.0 / 1001.0}) {  // frames 30k, 60k at 1001k ms
        const long long per = std::llround(fps * 1001.0 / 1000.0);
        for (long long k = 1; k < 20000; ++k) {
            ASSERT_EQ(in_frames_at(ComparedRange{1001 * k, 0, RangeUnit::milliseconds}, fps).start, per * k)
                << fps << " " << k;
        }
    }
}

// A time to the millisecond (the Options panel's Range, hh:mm:ss.zzz) covers
// the frames whose times are in it, as a range of whole seconds does; CVVDP
// scores the nearest whole seconds, as of a range of frames.
TEST(FrameRange, ARangeOfMillisecondsIsTheFramesInIt) {
    const ComparedRange ms{2500, 4250, RangeUnit::milliseconds};
    // At 24 fps: frame 60 is at 2.5 s, frame 102 at 4.25 s (past the range).
    EXPECT_EQ(in_frames_at(ms, 24.0), (ComparedRange{60, 102, RangeUnit::frames}));
    EXPECT_EQ(compared_frames(ms, 24.0), std::pair(60LL, std::optional(102LL)));
    // Between frames: from the first after it (2.51 s: frame 61, at 2.5417 s).
    EXPECT_EQ(compared_frames(ComparedRange{2510, 0, RangeUnit::milliseconds}, 24.0),
              std::pair(61LL, std::optional<long long>()));
    // At 24000/1001 fps, frame 1438 is at 59.9766 s, 1439 at 60.0183 s and
    // 1440 at 60.06 s, shown as 59.977, 60.018 and 60.060 s (Metric Graphs):
    // a time names the frame within half a millisecond of it, so 59.977 is
    // frame 1438 and 60.018 frame 1439, and 59.978 to 60.018 s has no frame.
    const double film = 24000.0 / 1001.0;
    EXPECT_EQ(compared_frames(ComparedRange{60000, 60020, RangeUnit::milliseconds}, film),
              std::pair(1439LL, std::optional(1440LL)));
    EXPECT_EQ(compared_frames(ComparedRange{59976, 60019, RangeUnit::milliseconds}, film),
              std::pair(1438LL, std::optional(1440LL)));
    EXPECT_EQ(compared_frames(ComparedRange{59977, 60018, RangeUnit::milliseconds}, film),
              std::pair(1438LL, std::optional(1439LL)));
    EXPECT_EQ(compared_frames(ComparedRange{59978, 60018, RangeUnit::milliseconds}, film),
              std::pair(1439LL, std::optional(1439LL)));
    // At 24 fps frame 100 is at 4.1667 s, shown as 4.167: typed, it is frame 100.
    EXPECT_EQ(compared_frames(ComparedRange{4167, 0, RangeUnit::milliseconds}, 24.0),
              std::pair(100LL, std::optional<long long>()));
    // Whole seconds in milliseconds are the seconds' frames.
    for (const double fps : {24.0, film, 25.0, 30000.0 / 1001.0, 50.0, 60000.0 / 1001.0}) {
        EXPECT_EQ(compared_frames(ComparedRange{7000, 93000, RangeUnit::milliseconds}, fps),
                  compared_frames(ComparedRange{7, 93, RangeUnit::seconds}, fps))
            << fps;
    }
    // An end under a frame in is frame 1, never "to the end".
    EXPECT_EQ(in_frames_at(ComparedRange{0, 1, RangeUnit::milliseconds}, 24.0),
              (ComparedRange{0, 1, RangeUnit::frames}));
    // Decoded and scored as the frames they are; CVVDP the nearest seconds.
    EXPECT_EQ(frame_range(ms, 24.0, 1, true), frame_range(ComparedRange{60, 102, RangeUnit::frames}, 24.0, 1, true));
    EXPECT_EQ(cvvdp_seconds_of(ms, 24.0, 480), (ComparedRange{3, 4, RangeUnit::seconds}));  // 2.5 to 4.25 s
    EXPECT_FALSE(ms.in_seconds());
    EXPECT_TRUE((ComparedRange{2, 4, RangeUnit::seconds}).in_seconds());
    // A child process is told the unit in two words, as ever; frames win where both are set.
    VmafOptions in_ms;
    in_ms.set_compared_range(ComparedRange{2500, 4000, RangeUnit::milliseconds});
    nlohmann::json request = options_json(in_ms);
    EXPECT_EQ(request["range_in_frames"], false);
    EXPECT_EQ(request["range_in_milliseconds"], true);
    EXPECT_EQ(options_from(request).compared_range(), in_ms.compared_range());
    request["range_in_frames"] = true;
    EXPECT_EQ(options_from(request).range_unit, RangeUnit::frames);

    EXPECT_EQ(range_time_text(62500), "0:01:02.500");
    EXPECT_EQ(range_time_text(3723004), "1:02:03.004");
    EXPECT_EQ(range_time_text(5576279), "1:32:56.279");
}

// A range of time is whole seconds where both its ends are, so that it is the
// range (and saved scores' identity) it has always been; milliseconds
// otherwise, with an identity of their own.
TEST(FrameRange, ATimeRangeIsWholeSecondsWhereItCanBe) {
    VmafOptions options;
    options.set_time_range(10000, 20000);
    EXPECT_EQ(options.compared_range(), (ComparedRange{10, 20, RangeUnit::seconds}));
    options.set_time_range(10500, 20000);
    EXPECT_EQ(options.compared_range(), (ComparedRange{10500, 20000, RangeUnit::milliseconds}));
    EXPECT_EQ(options.range_time_ms(options.range_end), 20000);
    options.set_time_range(0, 0);
    EXPECT_TRUE(options.compared_range().whole());
    EXPECT_EQ(options.range_unit, RangeUnit::seconds);

    const VideoInfo video = [] {
        VideoInfo info;
        info.fps = 24.0;
        info.duration = 60.0;
        info.width = 1920;
        info.height = 1080;
        return info;
    }();
    const auto identity = [&video](long long start_ms, long long end_ms) {
        VmafOptions ranged;
        ranged.set_time_range(start_ms, end_ms);
        return analysis_request(ranged, {"psnr"}, {}, CvvdpSettings{}, video, video).recipe.identity();
    };
    VmafOptions seconds;
    seconds.range_start = 10;
    seconds.range_end = 20;
    EXPECT_EQ(identity(10000, 20000),
              analysis_request(seconds, {"psnr"}, {}, CvvdpSettings{}, video, video).recipe.identity());
    const nlohmann::json ms = identity(10500, 20000);
    EXPECT_EQ(ms["range_unit"], "milliseconds");
    EXPECT_NE(ms, identity(10000, 20000));
    EXPECT_FALSE(identity(10000, 20000).contains("range_unit"));
}

// A saved comparison is found by its recipe's identity: each unit's text in
// it, byte for byte, is the one its scores were saved under (a range of
// seconds and the whole videos have none).
TEST(FrameRange, EachUnitKeepsItsSavedIdentity) {
    VideoInfo video;
    video.fps = 24.0;
    video.duration = 60.0;
    video.width = 1920;
    video.height = 1080;
    const auto identity = [&video](const ComparedRange& range) {
        VmafOptions options;
        options.set_compared_range(range);
        return analysis_request(options, {"psnr"}, {}, CvvdpSettings{}, video, video).recipe.identity().dump();
    };
    // The keys in their saved (sorted) order: the range's end, then its start and unit after the crops.
    const auto saved = [](const std::string& end, const std::string& start_and_unit) {
        return R"({"crop_mode":"auto","duration_limit":)" + end +
               R"(,"manual_distorted_crop":null,"manual_source_crop":null,)" + start_and_unit +
               R"("resample_test":null,"scale_direction":"source_to_distorted"})";
    };
    EXPECT_EQ(identity(ComparedRange{}), saved("0.0", ""));
    EXPECT_EQ(identity(ComparedRange{10, 20, RangeUnit::seconds}), saved("20.0", R"("range_start":10.0,)"));
    EXPECT_EQ(identity(ComparedRange{240, 480, RangeUnit::frames}),
              saved("480.0", R"("range_start":240.0,"range_unit":"frames",)"));
    EXPECT_EQ(identity(ComparedRange{10500, 20000, RangeUnit::milliseconds}),
              saved("20000.0", R"("range_start":10500.0,"range_unit":"milliseconds",)"));
    EXPECT_EQ(identity(ComparedRange{0, 0, RangeUnit::frames}), saved("0.0", ""));
}

// A range a subsampled run scores nothing of (every 50th frame, frames
// 101-110) is refused before the run; one that holds a multiple of the step,
// or a run of every frame, is not. A lead moves where the range starts.
TEST(FrameRange, ARangeWithNoSubsampledFrameIsRefused) {
    EXPECT_TRUE(subsampled_range_problem(frame_range(ComparedRange{101, 111, RangeUnit::frames}, 24.0, 50, false), 50));
    EXPECT_FALSE(
        subsampled_range_problem(frame_range(ComparedRange{100, 111, RangeUnit::frames}, 24.0, 50, false), 50));
    EXPECT_FALSE(subsampled_range_problem(frame_range(ComparedRange{101, 111, RangeUnit::frames}, 24.0, 1, false), 1));
    EXPECT_FALSE(subsampled_range_problem(frame_range(ComparedRange{101, 0, RangeUnit::frames}, 24.0, 50, false), 50));
    EXPECT_TRUE(subsampled_range_problem(
        with_leads(frame_range(ComparedRange{0, 140, RangeUnit::frames}, 24.0, 50, false), Leads{101, 0}, 50), 50));
}

// The Range unit switched (Options > Range, Time or Frames): the same frames
// in the other unit, and where it is switched back with no edit, the range
// as it was typed rather than rounded to frames' times.
TEST(FrameRange, SwitchingTheRangeUnitKeepsTheRange) {
    const double film = 24000.0 / 1001.0;
    // Time to frames and back: whole seconds at 24 fps are whole seconds again.
    EXPECT_EQ(range_in_unit(ComparedRange{10, 20, RangeUnit::seconds}, true, 24.0),
              (ComparedRange{240, 480, RangeUnit::frames}));
    EXPECT_EQ(range_in_unit(ComparedRange{240, 480, RangeUnit::frames}, false, 24.0),
              (ComparedRange{10, 20, RangeUnit::seconds}));
    // At 24000/1001 a second's first frame is past its start: 30 s is frame
    // 720, at 30.030 s.
    const ComparedRange seconds{30, 60, RangeUnit::seconds};
    const std::optional<ComparedRange> frames = range_in_unit(seconds, true, film);
    ASSERT_TRUE(frames);
    EXPECT_EQ(*frames, (ComparedRange{720, 1439, RangeUnit::frames}));
    const std::optional<ComparedRange> times = range_in_unit(*frames, false, film);
    ASSERT_TRUE(times);
    EXPECT_EQ(*times, (ComparedRange{30030, 60018, RangeUnit::milliseconds}));
    EXPECT_EQ(range_in_unit(*times, true, film), frames);  // the same frames
    // Every frame's time reads back as that frame, at the usual rates.
    for (const double fps : {film, 24.0, 25.0, 30000.0 / 1001.0, 50.0, 60000.0 / 1001.0, 120.0}) {
        for (long long frame = 1; frame < 20000; frame += 7) {
            const std::optional<ComparedRange> time =
                range_in_unit(ComparedRange{frame, frame + 5, RangeUnit::frames}, false, fps);
            ASSERT_TRUE(time) << fps;
            EXPECT_EQ(range_in_unit(*time, true, fps), (ComparedRange{frame, frame + 5, RangeUnit::frames}))
                << fps << " " << frame;
        }
    }
    // Frame 16999 at 24000/1001 is at 708.99996 s, shown as 709.000, but
    // second 709 starts at frame 17000: kept in milliseconds, not one frame
    // lost to whole seconds.
    const std::optional<ComparedRange> edge = range_in_unit(ComparedRange{16999, 0, RangeUnit::frames}, false, film);
    ASSERT_TRUE(edge);
    EXPECT_EQ(*edge, (ComparedRange{709000, 0, RangeUnit::milliseconds}));
    EXPECT_EQ(range_in_unit(*edge, true, film), (ComparedRange{16999, 0, RangeUnit::frames}));
    // Its end then set to 0:12:00: still from frame 16999, not second 709's.
    EXPECT_EQ(time_range_at(709000, 720000, film), (ComparedRange{709000, 720000, RangeUnit::milliseconds}));
    EXPECT_EQ(time_range_at(10000, 20000, 24.0), (ComparedRange{10, 20, RangeUnit::seconds}));
    EXPECT_EQ(time_range_at(709000, 720000, 0.0), (ComparedRange{709, 720, RangeUnit::seconds}));  // no rate: as typed
    // To the end stays to the end; the whole videos stay whole; a unit's own range is itself.
    EXPECT_EQ(range_in_unit(ComparedRange{100, 0, RangeUnit::frames}, false, 24.0),
              (ComparedRange{4167, 0, RangeUnit::milliseconds}));
    EXPECT_EQ(range_in_unit(ComparedRange{}, true, film), (ComparedRange{0, 0, RangeUnit::frames}));
    EXPECT_EQ(range_in_unit(ComparedRange{0, 0, RangeUnit::frames}, false, film), ComparedRange{});
    EXPECT_EQ(range_in_unit(ComparedRange{2500, 4000, RangeUnit::milliseconds}, false, 0.0),
              (ComparedRange{2500, 4000, RangeUnit::milliseconds}));
    // No frame rate (no reference yet): no other unit.
    EXPECT_FALSE(range_in_unit(seconds, true, 0.0));

    // Switched to frames and back with no edit: the range as typed.
    const ComparedRange to_frames = switch_range_unit(seconds, std::nullopt, true, film);
    EXPECT_EQ(to_frames, (ComparedRange{720, 1439, RangeUnit::frames}));
    EXPECT_EQ(switch_range_unit(to_frames, seconds, false, film), seconds);
    const ComparedRange typed_frames{100, 220, RangeUnit::frames};
    const ComparedRange to_time = switch_range_unit(typed_frames, std::nullopt, false, film);
    EXPECT_EQ(switch_range_unit(to_time, typed_frames, true, film), typed_frames);
    // Edited in between: the edited range in the other unit, not the old one.
    EXPECT_EQ(switch_range_unit(ComparedRange{720, 1500, RangeUnit::frames}, seconds, false, film),
              range_in_unit(ComparedRange{720, 1500, RangeUnit::frames}, false, film).value());
    // Without a frame rate: the whole videos, and the range typed again on the way back.
    EXPECT_EQ(switch_range_unit(seconds, std::nullopt, true, 0.0), (ComparedRange{0, 0, RangeUnit::frames}));
    EXPECT_EQ(switch_range_unit(ComparedRange{0, 0, RangeUnit::frames}, seconds, false, 0.0), seconds);
    EXPECT_EQ(switch_range_unit(ComparedRange{5, 9, RangeUnit::frames}, seconds, false, 0.0), ComparedRange{});
}

// Scores loaded from a file tell their range by their frames: on whole
// seconds' edges a range of seconds, else of frames.
TEST(FrameRange, AScoresFramesSayWhetherItWasARangeOfFrames) {
    MetricProvenance provenance;
    EXPECT_EQ(scored_frames(provenance, 50.0), std::nullopt);
    mark_range(provenance, frame_range(ComparedRange{100, 220, RangeUnit::frames}, 50.0, 1, true));
    EXPECT_EQ(scored_frames(provenance, 50.0), (ComparedRange{100, 220, RangeUnit::frames}));
    mark_range(provenance, frame_range(ComparedRange{101, 0, RangeUnit::frames}, 50.0, 1, true));
    EXPECT_EQ(scored_frames(provenance, 50.0), (ComparedRange{101, 0, RangeUnit::frames}));
    mark_range(provenance, frame_range(2, 4, 50.0, 1, true));
    EXPECT_EQ(scored_frames(provenance, 50.0), (ComparedRange{2, 4, RangeUnit::seconds}));
}

// Each video's lead (KI-28 step 2): frames stay the reference's; the test
// video's own are moved by the leads' difference, and nothing is paired
// before the reference's lead or decoded before the test video's first.
TEST(FrameRange, LeadsKeepTheReferencesNumbers) {
    // The test starts 36 frames later: its frame N + 36 pairs with the reference's N.
    const FrameRange later = with_leads(frame_range(ComparedRange{}, 24.0, 1, true), Leads{0, 36}, 1);
    EXPECT_EQ(later.start, 0);
    EXPECT_EQ(test_frames(later).decode_start, 36);
    EXPECT_EQ(source_frames(later).decode_start, 0);
    // The test cut 48 frames into the reference: the reference's frame 48 pairs with its first.
    const FrameRange earlier = with_leads(frame_range(ComparedRange{}, 24.0, 1, true), Leads{48, 0}, 1);
    EXPECT_EQ(earlier.start, 48);
    EXPECT_EQ(earlier.decode_start, 48);
    EXPECT_EQ(test_frames(earlier).decode_start, 0);
    EXPECT_EQ(test_frames(earlier).start, 0);
    // A range of the reference's frames with VMAF's look back, every 5th frame: decoded from the test
    // video's first at the earliest, on a multiple of the step.
    const FrameRange ranged =
        with_leads(frame_range(ComparedRange{60, 100, RangeUnit::frames}, 24.0, 5, true), Leads{48, 0}, 5);
    EXPECT_EQ(ranged.start, 60);
    EXPECT_EQ(ranged.decode_start, 50);
    EXPECT_EQ(*ranged.end, 100);
    EXPECT_EQ(test_frames(ranged).decode_start, 2);
}

// RB74: where the pairs end is the shorter video's end after the leads, in the reference's frames. Without them, a
// range past the test video's own length got the seconds at that length, outside the range.
TEST(FrameRange, CvvdpsSecondsAreOfTheFramesTheLeadsPair) {
    const auto seconds = [](long long start, long long end) { return ComparedRange{start, end, RangeUnit::seconds}; };
    const auto frames = [](long long start, long long end) { return ComparedRange{start, end, RangeUnit::frames}; };
    // The test video is the reference's last 720 frames of 1440, at 24 fps.
    EXPECT_EQ(cvvdp_seconds(frames(1000, 1400), 24.0, 1440, 720, Leads{720, 0}), seconds(42, 58));
    EXPECT_EQ(cvvdp_seconds(frames(1000, 1500), 24.0, 1440, 720, Leads{720, 0}), seconds(42, 60));
    EXPECT_EQ(cvvdp_seconds(frames(1000, 0), 24.0, 1440, 720, Leads{720, 0}), seconds(42, 0));
    // From before the lead: from the lead's second, also where the range's nearest seconds end before it.
    EXPECT_EQ(cvvdp_seconds(frames(500, 1000), 24.0, 1440, 730, Leads{710, 0}), seconds(29, 42));
    EXPECT_EQ(cvvdp_seconds(frames(500, 704), 24.0, 1440, 740, Leads{700, 0}), seconds(29, 30));
    // The test video's own first 100 frames are passed over: 900 pairs of 1,000 frames each.
    EXPECT_EQ(cvvdp_seconds(frames(800, 1000), 24.0, 1000, 1000, Leads{0, 100}), seconds(33, 38));
}

// A lead below 0, as a damaged file can say, is none, and a resolution test, which has one video, has none.
TEST(FrameRange, LeadsAreFramesFromZeroOfTwoVideos) {
    EXPECT_EQ((Leads{-5, 3}), (Leads{0, 3}));
    EXPECT_EQ((Leads{48, 12}).pairs_end(1000, 500), 536);   // the test video ends first: its frame 500 is past it
    EXPECT_EQ((Leads{48, 12}).pairs_end(1000, 2000), 1000);  // the reference does
    VmafOptions options;
    options.leads = Leads{48, 12};
    EXPECT_EQ(options.pair_leads(), (Leads{48, 12}));
    options.resample_test = ResampleTarget{1280, "720p"};
    EXPECT_FALSE(options.pair_leads().any());
}

// ---------------------------------------------------------------------------
// Found by an independent review of step 2 (2026-12-01).

// Both leads at once (by hand: a test video with 12 frames of its own first,
// cut 48 frames into the reference): the pairs start at the reference's frame
// 48, yet decoding starts at its frame 36, where the test video's first frame
// is, so the 12 pairs before both leads (the frames the test lead passes over)
// are fed to the metrics that look around (CVVDP, VMAF's motion, XPSNR).
TEST(FrameRange, Review2NothingBeforeEitherLeadIsDecoded) {
    const FrameRange range = with_leads(frame_range(ComparedRange{}, 24.0, 1, true), Leads{48, 12}, 1);
    EXPECT_EQ(range.start, 48);
    EXPECT_EQ(range.decode_start, 48) << "the reference's frames 36-47 are paired with the test's 0-11 as look-back";
    EXPECT_GE(test_frames(range).decode_start, 12) << "the test video's first 12 frames are its lead";
}

// A range that ends at or before the reference's lead has no frame: it is
// refused before the run (each route failed on it, and CVVDP "scored" 0
// frames), in frames and in seconds.
TEST(FrameRange, Review2ARangeBeforeTheLeadHasNoFrame) {
    VideoInfo reference;
    reference.fps = 24;
    reference.duration = 78;
    VideoInfo test = reference;
    test.duration = 76;
    const auto problem = [&](const ComparedRange& range) { return pair_problem(reference, test, range, Leads{48, 0}); };
    ASSERT_TRUE(problem({0, 40, RangeUnit::frames}));
    EXPECT_EQ(problem({0, 40, RangeUnit::frames})->text, "The range contains no frame of the videos.");
    ASSERT_TRUE(problem({0, 1, RangeUnit::seconds}));
    EXPECT_EQ(problem({0, 1, RangeUnit::seconds})->text, "The range contains no frame of the videos.");
    EXPECT_FALSE(problem({10, 60, RangeUnit::frames}));  // frames 48-59
}

}  // namespace
}  // namespace vml
