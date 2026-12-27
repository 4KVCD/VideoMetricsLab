// Packet parsing, graphs and exports use the original Python answers and small hand-calculated streams.
#include "vml/bitrate.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "reference.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using test::reference_number;
using test::reference_numbers;

template <typename Number>
void expect_numbers(const std::vector<double>& expected, const std::vector<Number>& actual, const char* field) {
    ASSERT_EQ(actual.size(), expected.size()) << field;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_TRUE(test::same_number(expected[i], actual[i]))
            << field << "[" << i << "]: " << expected[i] << " vs " << actual[i];
    }
}

void expect_plot(const Json& expected, const BitratePlot& plot, const char* graph) {
    SCOPED_TRACE(graph);
    expect_numbers(reference_numbers(expected.at("times")), plot.times, "times");
    expect_numbers(reference_numbers(expected.at("values")), plot.values, "values");
    EXPECT_EQ(expected.at("axis_label"), plot.axis_label);
    EXPECT_EQ(expected.at("value_label"), plot.value_label);
}

TEST(Bitrate, ReadsThePacketsAndDrawsTheGraphsAsThePythonAppDoes) {
    EXPECT_THROW(analyze_video_bitrate("", VideoInfo{}, CancelToken{}), BitrateError);
    EXPECT_THROW(bitrate_data("bad", {0.0}, {1.0}, {100}, {}), std::invalid_argument);
    const auto reference = test::load_reference("bitrate.json");
    const auto& reads = reference.at("reads");
    EXPECT_EQ(reads.size(), 4U);
    for (const auto& item : reads) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        PacketList packets(reference_number(item.at("fps")));
        for (const auto& line : item.at("lines")) packets.add(line.get<std::string>());
        const auto& expected = item.at("expected");
        if (expected.contains("error")) {
            try {
                packets.finish("clip.mkv");
                ADD_FAILURE() << "no error";
            } catch (const BitrateError& error) {
                EXPECT_EQ(expected.at("error"), std::string(error.what()));
            }
            continue;
        }
        const auto data = packets.finish("clip.mkv");
        expect_numbers(reference_numbers(expected.at("times")), data.times, "times");
        expect_numbers(reference_numbers(expected.at("durations")), data.durations, "durations");
        EXPECT_EQ(data.sizes, expected.at("sizes").get<std::vector<long long>>());
        EXPECT_EQ(data.keyframes, expected.at("keyframes").get<std::vector<bool>>());
    }

    const auto& streams = reference.at("streams");
    EXPECT_EQ(streams.size(), 6U);
    const auto check = [](const Json& expected, const char* field, double actual) {
        const double value = reference_number(expected.at(field));
        EXPECT_TRUE(test::same_number(value, actual)) << field << ": " << value << " vs " << actual;
    };
    for (const auto& item : streams) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const auto data = bitrate_data(
            "stream.mkv", reference_numbers(item.at("times")), reference_numbers(item.at("durations")),
            item.at("sizes").get<std::vector<long long>>(), item.at("keyframes").get<std::vector<bool>>());
        check(item, "start_time", data.start_time());
        check(item, "end_time", data.end_time());
        check(item, "duration", data.duration());
        EXPECT_EQ(item.at("total_bytes"), data.total_bytes());
        const auto& summary = item.at("summary");
        check(summary, "average_kbps", data.summary.average_kbps);
        check(summary, "minimum_kbps", data.summary.minimum_kbps);
        check(summary, "maximum_kbps", data.summary.maximum_kbps);
        for (const bool adjust : {true, false}) {
            const std::string variant = adjust ? "true" : "false";
            SCOPED_TRACE("adjust_start=" + variant);
            const auto bins = second_bins(data, adjust);
            const auto& expected = item.at("bins").at(variant);
            expect_numbers(reference_numbers(expected.at("starts")), bins.starts, "bin starts");
            expect_numbers(reference_numbers(expected.at("ends")), bins.ends, "bin ends");
            expect_numbers(reference_numbers(expected.at("rates")), bins.rates, "bin rates");
            const auto& plots = item.at("plots");
            expect_plot(plots.at("frame|" + variant), frame_plot(data, adjust), "frame");
            expect_plot(plots.at("second|" + variant), second_plot(data, adjust), "second");
            expect_plot(plots.at("gop|" + variant), gop_plot(data, adjust), "gop");
        }
    }
}

BitrateData late_stream() {
    return bitrate_data("clip.mkv", {10.0, 10.5, 11.0, 11.5}, {0.5, 0.5, 0.5, 0.5},
                        {1000, 500, 2000, 500}, {true, false, true, false});
}

TEST(Bitrate, WritesEachGraphsFiguresAsCsvAndJson) {
    const auto data = late_stream();
    const GopBins gops = gop_bins(data, true);
    EXPECT_EQ(gops.frames, (std::vector<long long>{2, 2}));
    EXPECT_EQ(gops.bytes, (std::vector<long long>{1500, 2500}));
    EXPECT_EQ(gops.rates, (std::vector<double>{12.0, 20.0}));
    EXPECT_EQ(frames_csv(data, true),
              "frame,time_s,size_bytes,keyframe\r\n0,0.000000,1000,1\r\n1,0.500000,500,0\r\n2,1.000000,2000,1\r\n"
              "3,1.500000,500,0\r\n");
    EXPECT_EQ(seconds_csv(data, true), "start_s,end_s,kbps\r\n0.000000,1.000000,12.0\r\n1.000000,2.000000,20.0\r\n");
    EXPECT_EQ(seconds_csv(data, false), "start_s,end_s,kbps\r\n10.000000,11.000000,12.0\r\n11.000000,12.000000,20.0\r\n");
    EXPECT_EQ(gops_csv(data, false),
              "start_s,end_s,frames,bytes,kbps\r\n10.000000,11.000000,2,1500,12.0\r\n11.000000,12.000000,2,2500,20.0\r\n");
    EXPECT_EQ(frames_csv(data, false),
              "frame,time_s,size_bytes,keyframe\r\n0,10.000000,1000,1\r\n1,10.500000,500,0\r\n"
              "2,11.000000,2000,1\r\n3,11.500000,500,0\r\n");
    const auto expected = nlohmann::ordered_json::parse(R"({
        "frames":{"columns":["frame","time_s","size_bytes","keyframe"],
                  "rows":[[0,10,1000,1],[1,10.5,500,0],[2,11,2000,1],[3,11.5,500,0]]},
        "seconds":{"columns":["start_s","end_s","kbps"],"rows":[[10,11,12],[11,12,20]]},
        "gops":{"columns":["start_s","end_s","frames","bytes","kbps"],"rows":[[10,11,2,1500,12],[11,12,2,2500,20]]}
    })");
    EXPECT_EQ(figures_json(data, false), expected);
}

TEST(Bitrate, SummarizesAFrameRangeAsAStreamOfItsFrames) {
    const auto data = late_stream();
    const auto figures = [](const std::optional<BitrateSummary>& summary) {
        return summary ? std::vector<double>{summary->average_kbps, summary->minimum_kbps, summary->maximum_kbps}
                       : std::vector<double>{};
    };
    EXPECT_EQ(figures(data.summary), (std::vector<double>{16.0, 12.0, 20.0}));
    EXPECT_EQ(figures(frames_summary(data, 0, 3)), figures(data.summary));
    EXPECT_EQ(figures(frames_summary(data, 1, 2)), (std::vector<double>{20.0, 20.0, 20.0}));  // 10.5 to 11.5 s
    EXPECT_EQ(figures(frames_summary(data, 2, 99)), (std::vector<double>{20.0, 20.0, 20.0}));  // to the end
    EXPECT_EQ(figures(frames_summary(data, 1, 1)), (std::vector<double>{8.0, 8.0, 8.0}));  // half a second
    EXPECT_FALSE(frames_summary(data, 4, 9));
    EXPECT_FALSE(frames_summary(data, 2, 1));
    const BitrateData instant = bitrate_data("still.mkv", {3.0}, {0.0}, {800}, {true});
    EXPECT_EQ(figures(frames_summary(instant, 0, 0)), (std::vector<double>{0.0, 0.0, 0.0}));
}

TEST(Bitrate, FramesBetweenTimesAndOtherFrameRates) {
    const BitrateData two = bitrate_data("a", {0.0, 0.5, 1.0, 1.5}, std::vector<double>(4, 0.5),
                                         std::vector<long long>(4, 100), std::vector<bool>(4, false));
    const BitrateData four = bitrate_data("b", {0.0, 0.25, 0.5, 0.75, 1.0}, std::vector<double>(5, 0.25),
                                          std::vector<long long>(5, 100), std::vector<bool>(5, false));
    EXPECT_EQ(frames_between(two, 0.5, 1.0), std::make_pair(1LL, 2LL));
    EXPECT_EQ(frames_between(four, 0.5, 1.0), std::make_pair(2LL, 4LL));
    EXPECT_EQ(frames_between(two, 0.6, 0.9), std::nullopt);  // no frame starts in it
    EXPECT_EQ(frames_between(two, 0.4996, 0.5), std::make_pair(1LL, 1LL));
    EXPECT_EQ(frames_between(two, 1.0, 0.5), std::nullopt);  // the wrong way round
    EXPECT_TRUE(other_frame_rates(two, four));
    EXPECT_FALSE(other_frame_rates(two, two));
    const BitrateData one = bitrate_data("c", {0.0}, {0.5}, {100}, {true});
    EXPECT_FALSE(other_frame_rates(two, one));  // one frame has no rate to differ by
}

TEST(Bitrate, ReadsARawStreamAtItsFrameRate) {
    VideoInfo raw;
    raw.path = "clip.hevc";
    raw.format_name = "hevc";
    raw.timed_raw = true;
    raw.fps = 120;
    const std::vector<std::string> timed = bitrate_command("ffprobe", raw);
    const auto rate = std::find(timed.begin(), timed.end(), "-framerate");
    ASSERT_NE(rate, timed.end());
    ASSERT_NE(rate + 1, timed.end());
    EXPECT_EQ(*(rate + 1), "120.0");
    EXPECT_EQ(timed.back(), "clip.hevc");

    // Its packets' times are frames at that rate: ffprobe's raw HEVC parser
    // gives most of them 1 microsecond (HoneyBee's 4K stream: 550 of 600).
    PacketList packets(120, true);
    for (const char* duration : {"0.008333", "0.000001", "0.000001"}) {
        packets.add(std::string("pts_time=N/A|dts_time=N/A|duration_time=") + duration + "|size=1000|pos=0|flags=___");
    }
    const BitrateData data = packets.finish("clip.hevc");
    EXPECT_DOUBLE_EQ(data.duration(), 3.0 / 120);
    EXPECT_DOUBLE_EQ(data.times.back(), 2.0 / 120);
    // 5 s of it are 5 seconds, not 6 (the durations summed came to
    // 5.000000000000038).
    PacketList five_seconds(120, true);
    for (int frame = 0; frame < 600; ++frame) {
        five_seconds.add("pts_time=N/A|dts_time=N/A|duration_time=0.000001|size=1000|pos=0|flags=___");
    }
    EXPECT_EQ(second_bins(five_seconds.finish("clip.hevc"), true).starts.size(), 5U);

    VideoInfo scaled;
    scaled.path = "clip.mkv";
    scaled.scaled_to = std::pair(1920, 1080);
    const std::vector<std::string> plain = bitrate_command("ffprobe", scaled);
    EXPECT_EQ(std::find(plain.begin(), plain.end(), "-reinit_filter"), plain.end());
    EXPECT_EQ(std::find(plain.begin(), plain.end(), "-framerate"), plain.end());
}

TEST(Bitrate, SubtractsTwoGraphsFrameByFrameOrOverTime) {
    const double nan = std::nan("");
    const BitratePlot first{{0.0, 0.5, 1.0}, {10, 20, 30}, "Frame size (kbit)", "kbit"};
    const BitratePlot second{{0.1, 0.6}, {4, 25}, "", ""};
    const auto frames = frame_difference_plot(first, second);
    EXPECT_EQ(frames.times, first.times);
    expect_numbers({6, -5, nan}, frames.values, "frames");
    EXPECT_EQ(frames.axis_label, "Frame size (kbit)");

    // Snap the 1 ms overlap and gap to the following step start.
    const BitratePlot a{{0, 1, 1, 2.001, 2, 3}, {10, 10, 20, 20, 30, 30}, "Video bitrate (kb/s)", "kb/s"};
    const BitratePlot b{{0.5, 1.999, 2, 3}, {4, 4, 5, 5}, "", ""};
    const auto difference = step_difference_plot(a, b);
    EXPECT_EQ(difference.times, (std::vector<double>{0, 0.5, 0.5, 1, 1, 2, 2, 3}));
    expect_numbers({nan, nan, 6, 6, 16, 16, 25, 25}, difference.values, "overlapping steps");
    EXPECT_EQ(difference.value_label, "kb/s");

    const auto apart = step_difference_plot(a, {{5, 6}, {1, 1}, "", ""});
    EXPECT_EQ(apart.times, (std::vector<double>{0, 1, 1, 2, 2, 3, 3, 5, 5, 6}));
    expect_numbers(std::vector<double>(10, nan), apart.values, "disjoint steps");
}

}  // namespace
}  // namespace vml
