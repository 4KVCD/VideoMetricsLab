#include "vml/ffprobe.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>
#include <string>

#include "reference.h"
#include "test_scopes.h"
#include "vml/geometry.h"
#include "vml/matroska.h"
#include "vml/platform/system.h"
#include "vml/run_json.h"

namespace vml {
namespace {

using Json = nlohmann::json;

TEST(Ffprobe, ReadsTheVideosDetailsAsThePythonAppDoes) {
    const Json reference = test::load_reference("probe.json");
    ASSERT_FALSE(reference["cases"].empty());
    for (const Json& item : reference["cases"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        const std::filesystem::path path = platform::path_from_text(item["path"].get<std::string>());
        const Json& expected = item["expected"];
        const auto output = item.at("output").get<std::string>();
        if (expected.contains("error")) {
            EXPECT_EQ(test::rejection<ProbeError>([&] { video_info_from_probe(path, output); }),
                      expected.at("error").get<std::string>());
            continue;
        }
        const VideoInfo info = video_info_from_probe(path, output);
        EXPECT_EQ(platform::path_text(info.path), expected["path"].get<std::string>());
        EXPECT_EQ(info.width, expected["width"].get<int>());
        EXPECT_EQ(info.height, expected["height"].get<int>());
        EXPECT_EQ(info.fps, test::reference_number(expected["fps"]));
        EXPECT_EQ(info.duration, test::reference_number(expected["duration"]));
        EXPECT_EQ(info.nb_frames, expected["nb_frames"].get<long long>());
        EXPECT_EQ(info.codec_name, expected["codec_name"].get<std::string>());
        EXPECT_EQ(info.sar, expected["sar"].get<std::string>());
        EXPECT_EQ(info.pix_fmt, expected["pix_fmt"].get<std::string>());
        EXPECT_EQ(info.bit_rate, expected["bit_rate"].get<long long>());
        EXPECT_EQ(info.bit_rate_whole_file, expected["bit_rate_whole_file"].get<bool>());
        EXPECT_EQ(info.bit_rate_estimated, expected.value("bit_rate_estimated", false));
        EXPECT_EQ(info.nominal_fps, test::reference_number(expected["nominal_fps"]));
        EXPECT_EQ(info.average_fps, test::reference_number(expected["average_fps"]));
        EXPECT_EQ(info.color_range, expected["color_range"].get<std::string>());
        EXPECT_EQ(info.color_space, expected["color_space"].get<std::string>());
        EXPECT_EQ(info.color_transfer, expected["color_transfer"].get<std::string>());
        EXPECT_EQ(info.color_primaries, expected["color_primaries"].get<std::string>());
        EXPECT_EQ(info.chroma_location, expected["chroma_location"].get<std::string>());
        EXPECT_EQ(info.format_name, expected["format_name"].get<std::string>());
        EXPECT_EQ(info.start_offset, test::reference_number(expected["start_offset"]));
    }
}

TEST(Ffprobe, FrameSizesAreReadWithoutTheirSideData) {
    EXPECT_FALSE(listed_sizes_differ("3840,2160,\n3840,2160,\n", 3840, 2160));
    EXPECT_FALSE(listed_sizes_differ("3840,2160\n", 3840, 2160));
    EXPECT_TRUE(listed_sizes_differ("3840,2160,\n2560,1440,\n", 3840, 2160));
    EXPECT_TRUE(listed_sizes_differ("1920,1080\n", 3840, 2160));
    EXPECT_FALSE(listed_sizes_differ("", 3840, 2160));
}

TEST(Ffprobe, RejectsDecodingOrderEvenIfAnAlongsideReadAlsoFailed) {
    const test::Folder folder;
    // No media file. The native reader declines and the child supplies both timestamp lists.
    const auto path = folder / "misstamped.mkv";
    bool observed = false;
    const AlongsideProbe extra = [&](const VideoInfo& video, const CancelToken&) {
        observed = video.path == path && video.codec_name == "hevc";
        throw ProbeError("secondary failure");
    };
    const auto error = test::rejection<ProbeError>([&] {
        probe_video(path, VML_TEST_CHILD, {}, RateSample::later, nullptr, {extra});
    });
    EXPECT_TRUE(observed);
    EXPECT_NE(error.find("misstamped.mkv has its timestamps in decoding order"), std::string::npos) << error;
}

TEST(Ffprobe, TimestampsInDecodingOrderAreToldFromRightOnes) {
    const auto stamps = [](std::string_view listed) { return listed_timestamps(listed).value(); };
    EXPECT_EQ(stamps("-512\n-256\n0\n\n256\n"), (std::vector<long long>{-512, -256, 0, 256}));
    EXPECT_FALSE(listed_timestamps("0\nN/A\n512\n"));  // a raw stream's: no stamps to judge

    std::vector<long long> as_decoded;
    for (long long stamp = -512; stamp < 32 * 256 - 512; stamp += 256) {
        as_decoded.push_back(stamp);
    }
    EXPECT_TRUE(stamps_rise_as_stored(as_decoded));
    EXPECT_FALSE(stamps_rise_as_stored({0, 256, 512}));  // too few to say
    EXPECT_FALSE(stamps_rise_as_stored(stamps("626\n292\n125\n42\n0\n83\n209\n167\n250\n459\n375\n334\n417\n542\n"
                                              "501\n584\n")));  // an MKV stamped right
    EXPECT_FALSE(stamps_rise_as_stored({0, 20, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280}));

    EXPECT_TRUE(stamps_go_back_as_shown({768, 512, 1024, 256, 1280, 0}));
    EXPECT_FALSE(stamps_go_back_as_shown({0, 42, 83, 125, 167}));
}

// A 10 s, 800 kb/s Matroska file. Add only what distinguishes each probe.
struct Matroska {
    Json video{{"index", 0}, {"codec_type", "video"}, {"codec_name", "hevc"}, {"width", 1280}, {"height", 720},
               {"pix_fmt", "yuv420p10le"}, {"r_frame_rate", "24/1"}, {"avg_frame_rate", "24/1"}};
    Json format{{"duration", "10.0"}, {"size", "1000000"}, {"bit_rate", "800000"},
                {"format_name", "matroska,webm"}, {"tags", {{"ENCODER", "Lavf63.1.101"}}}};
    Json streams = Json::array();

    VideoInfo probe(const std::optional<PacketSample>& sample = {}, const std::optional<std::string>& writer = {}) const {
        Json data{{"streams", streams}, {"format", format}};
        data["streams"].push_back(video);  // cover art can precede the real video
        return video_info_from_probe("a.mkv", data.dump(), sample, writer);
    }
};

const Json opus{{"index", 1}, {"codec_type", "audio"}, {"codec_name", "opus"}};
const Json cover{{"index", 5}, {"codec_type", "video"}, {"codec_name", "mjpeg"}, {"disposition", {{"attached_pic", 1}}}};

TEST(Ffprobe, ReadsHdrAndChecksRotationsIndependentlyOfOtherSideData) {
    Matroska file;
    auto& metadata = file.video["side_data_list"];
    metadata.push_back({{"side_data_type", "Mastering display metadata"}, {"max_luminance", "10000000/10000"}});
    metadata.push_back({{"side_data_type", "Content light level metadata"}, {"max_content", 810}, {"max_average", 270}});
    const auto upright = file.probe();
    EXPECT_EQ(upright.mastering_display.at("max_luminance"), "10000000/10000");
    EXPECT_EQ(upright.content_light.at("max_content"), 810u);
    EXPECT_EQ(upright.content_light.at("max_average"), 270u);
    EXPECT_EQ(upright.rotation, 0);
    metadata.push_back({{"side_data_type", "Display Matrix"}, {"rotation", -180}});
    const auto turned = file.probe();
    EXPECT_EQ(turned.rotation, 180);
    EXPECT_FALSE(pair_problem(turned, turned, 0, 0));
    EXPECT_TRUE(pair_problem(turned, upright, 0, 0));
    metadata.back()["rotation"] = 90;
    EXPECT_EQ(file.probe().rotation, 90);
}

TEST(Ffprobe, DistinguishesSilentVideosFromUnprobedOnes) {
    Matroska file;
    EXPECT_EQ(VideoInfo{}.has_audio, std::nullopt);
    EXPECT_EQ(file.probe().has_audio, false);
    file.streams.push_back({{"codec_type", "subtitle"}, {"codec_name", "ass"}});
    EXPECT_EQ(file.probe().has_audio, false);
    file.streams.push_back(opus);
    EXPECT_EQ(file.probe().has_audio, true);
}

TEST(Ffprobe, DurationMayIncludeTheMatroskaLeadIn) {
    Matroska file;
    file.video["start_time"] = file.format["start_time"] = "0.125";
    file.format["duration"] = "10.124";
    file.video["tags"]["DURATION"] = "00:00:10.124000000";
    const auto info = file.probe();
    EXPECT_EQ(info.file_start_seconds, 0.125);
    EXPECT_EQ(info.start_offset, 0.0);
    EXPECT_EQ(info.duration, 10.124);  // saved fingerprint
    EXPECT_EQ(info.estimated_frame_count(), 240);
    file.video["tags"]["DURATION"] = "00:00:09.999000000";
    EXPECT_EQ(file.probe().estimated_frame_count(), 240);
}

TEST(Ffprobe, TheFirstShownPictureIsTheEarliestPackets) {
    EXPECT_EQ(earliest_listed_time("0.958000\n0.625000\nN/A\n0.292000\n0.000000\n0.083000\n"), 0.0);
    EXPECT_EQ(earliest_listed_time("0.125000\r\n0.208000\r\n"), 0.125);
    EXPECT_EQ(earliest_listed_time("N/A\n"), std::nullopt);
}

TEST(Ffprobe, PlainStatisticsOverrideLanguageTagsOnRemuxes) {
    Matroska file;
    file.video["r_frame_rate"] = file.video["avg_frame_rate"] = "24000/1001";
    auto& tags = file.video["tags"];
    tags = {{"BPS-eng", "30600748"}, {"DURATION-eng", "01:32:56.279000000"},
            {"NUMBER_OF_FRAMES-eng", "133697"}, {"NUMBER_OF_BYTES-eng", "21329788989"}};
    file.format["tags"]["ENCODER"] = "libebml v1.3.6 + libmatroska v1.5.0";
    file.format["duration"] = "5577.056000";  // audio runs past the video
    file.format["size"] = "22000000000";
    file.streams.push_back({{"index", 1}, {"codec_type", "audio"}, {"codec_name", "dts"}});
    const auto remux = file.probe();
    EXPECT_DOUBLE_EQ(remux.duration, 5576.279);
    EXPECT_EQ(remux.bit_rate, 30600748);
    EXPECT_FALSE(remux.bit_rate_estimated || remux.bit_rate_whole_file);
    EXPECT_EQ(remux.stream_bytes, 21329788989);
    EXPECT_EQ(remux.estimated_frame_count(), 133697);
    tags = {{"DURATION-eng", "01:00:00.0"}, {"duration", "01:32:56.279000000"}};
    EXPECT_DOUBLE_EQ(file.probe().duration, 5576.279);
    tags = {{"DURATION-IN-FRAMES-2", "01:00:00.0"}};
    EXPECT_DOUBLE_EQ(file.probe().duration, 5577.056);
}

// Lavf may copy stale tags. Only audio and video contribute to the 99.5–100%
// check. PGS sizes are uncompressed, and covers have no statistics.
TEST(Ffprobe, VerifiesTrackSizesAgainstTheFileAndItsActualWriter) {
    struct Case {
        const char* name;
        int video, audio;
        bool art, subtitles;
        std::optional<std::string> writer;
        int expected_video_rate;  // zero means only the file rate can be trusted
    };
    const Case cases[]{
        {"ordinary", 900000, 97000, false, false, {}, 720000},
        {"cover", 900000, 97000, true, false, {}, 720000},
        {"compressed PGS", 900000, 97000, true, true, {}, 720000},
        {"stale", 900000, 50000, false, false, {}, 0},
        {"99.5%", 900000, 95000, false, false, {}, 720000},
        {"one byte short", 900000, 94999, false, false, {}, 0},
        {"100%", 900000, 100000, false, false, {}, 720000},
        {"one byte over", 900000, 100001, false, false, {}, 0},
        {"half video", 500000, 500000, false, false, {}, 400000},
        {"under half", 499999, 500001, false, false, {}, 0},
        {"oversized audio", 900000, 120000, true, true, {}, 0},
        {"PGS masks gap", 892000, 97000, true, true, {}, 0},
        {"original Lavf", 892000, 97000, true, true, "Lavf61.7.100", 0},
        {"remux kept Lavf tag", 892000, 97000, true, true, "mkvmerge v94.0", 713600},
    };
    for (const auto& row : cases) {
        SCOPED_TRACE(row.name);
        Matroska file;
        file.video["tags"]["NUMBER_OF_BYTES"] = std::to_string(row.video);
        file.streams.push_back(opus);
        file.streams.back()["tags"]["NUMBER_OF_BYTES"] = std::to_string(row.audio);
        if (row.art) {
            file.streams.push_back(cover);
        }
        if (row.subtitles) {
            file.streams.push_back({{"index", 3}, {"codec_type", "subtitle"}, {"codec_name", "hdmv_pgs_subtitle"},
                                    {"tags", {{"NUMBER_OF_BYTES", "30000"}}}});
        }
        const auto info = file.probe({}, row.writer);
        const bool trusted = row.expected_video_rate != 0;
        EXPECT_EQ(info.bit_rate, trusted ? row.expected_video_rate : 800000);
        EXPECT_EQ(info.stream_bytes, trusted ? row.video : 0);
        EXPECT_EQ(info.bit_rate_whole_file, !trusted);
        EXPECT_FALSE(info.bit_rate_estimated);
    }
}

TEST(Ffprobe, RejectsCopiedBpsWithoutTrackSizes) {
    Matroska file;
    file.video["tags"]["BPS"] = "100000";
    file.format["size"] = "789000";
    file.format["bit_rate"] = "631200";
    EXPECT_EQ(file.probe().bit_rate, 631200);
    file.format["tags"]["ENCODER"] = "libebml v1.4.5 + libmatroska v1.7.1";
    EXPECT_EQ(file.probe().bit_rate, 100000);
}

// An EBML element: its ID's bytes, a one-byte size, its contents.
std::string element(const std::string& id, const std::string& contents) {
    return id + static_cast<char>(0x80 | contents.size()) + contents;
}

// The writing application is read from the Segment Info, before the first
// cluster, past whatever comes first (a Void); its padding is dropped.
TEST(Matroska, ReadsTheWritingApplicationFromTheSegmentInfo) {
    const std::string ebml_header = element("\x1A\x45\xDF\xA3", element("\x42\x82", "matroska"));
    const std::string segment_unknown_size = std::string("\x18\x53\x80\x67\x01", 5) + std::string(7, '\xFF');
    const std::string void_element = element("\xEC", std::string(4, '\0'));
    const std::string info = element("\x15\x49\xA9\x66",
                                     element("\x2A\xD7\xB1", std::string("\x0F\x42\x40", 3)) +
                                         element("\x4D\x80", "libebml v1.4.5 + libmatroska v1.7.1") +
                                         element("\x57\x41", std::string("mkvmerge v94.0\0\0", 16)));
    const std::string cluster = element("\x1F\x43\xB6\x75", element("\xE7", std::string(1, '\0')));
    const auto read = [](const std::string& bytes) {
        std::istringstream in(bytes, std::ios::binary);
        return matroska_writing_app(in);
    };
    EXPECT_EQ(read(ebml_header + segment_unknown_size + void_element + info + cluster), "mkvmerge v94.0");
    // No Info before the first cluster, a file that isn't Matroska, a cut header.
    EXPECT_EQ(read(ebml_header + segment_unknown_size + cluster + info), std::nullopt);
    EXPECT_EQ(read("RIFF$\x00\x00\x00WAVE"), std::nullopt);
    EXPECT_EQ(read(ebml_header.substr(0, 3)), std::nullopt);
}

TEST(Ffprobe, EstimateSubtractsFontsOverheadAudioAndSubtitlesButNotCoverArt) {
    Matroska file;
    file.format["duration"] = "100.0";
    file.format["size"] = "10000000";
    file.streams.push_back(opus);
    for (const int index : {2, 3}) {
        file.streams.push_back({{"index", index}, {"codec_type", "subtitle"}, {"codec_name", "ass"}});
    }
    file.streams.push_back({{"index", 4}, {"codec_type", "attachment"}, {"codec_name", "ttf"}, {"extradata_size", 100000}});
    file.streams.push_back(cover);

    PacketSample sample;
    sample.bytes = {{0, 9'000'000}, {1, 1'000'000}, {2, 5000}, {3, 5000}, {5, 50000}};
    sample.overhead = 0.01;
    sample.seconds = 120;  // longer than the file: its 100 s are read
    const VideoInfo info = file.probe(sample);
    EXPECT_EQ(info.bit_rate, 703280);  // (800,000 - 100,000 x 8 / 100) x 0.99 - 80,000 - 400 - 400
    EXPECT_TRUE(info.bit_rate_estimated);
    EXPECT_FALSE(info.bit_rate_whole_file);

    sample.bytes[1] = 100'000'000;  // more than the file: no estimate
    const VideoInfo too_much = file.probe(sample);
    EXPECT_EQ(too_much.bit_rate, 800000);
    EXPECT_TRUE(too_much.bit_rate_whole_file);

    const VideoInfo unsampled = file.probe(std::nullopt);  // the Opus track's rate is not known
    EXPECT_EQ(unsampled.bit_rate, 800000);
    EXPECT_TRUE(unsampled.bit_rate_whole_file);
}

TEST(Ffprobe, OnlyRawFilesHaveNoContainerOverhead) {
    Matroska file;
    file.video["codec_name"] = "h264";
    const auto contained = file.probe();
    EXPECT_EQ(contained.bit_rate, 800000);
    EXPECT_TRUE(contained.bit_rate_estimated);
    file.format["format_name"] = "h264";
    const auto raw = file.probe();
    EXPECT_EQ(raw.bit_rate, 800000);
    EXPECT_FALSE(raw.bit_rate_estimated || raw.bit_rate_whole_file);
}

TEST(Ffprobe, APacketSampleCountsEachStreamsBytesAndTheContainersShare) {
    const PacketSample sample =
        packet_sample_from_csv("0,1000,0\r\n1,200,1010\n1,40,N/A\n0,500,1300,\nnot,a,packet\n", 30);
    EXPECT_EQ(sample.bytes, (std::map<int, long long>{{0, 1500}, {1, 240}}));
    EXPECT_DOUBLE_EQ(sample.overhead, 1 - 1740.0 / 1800);
    EXPECT_EQ(sample.seconds, 30);

    EXPECT_EQ(packet_sample_from_csv("0,10,0\n0,10,1000\n", 30).overhead, 0.5);  // a gap, not the container's
    EXPECT_EQ(packet_sample_from_csv("0,10,0\n0,10,N/A\n", 30).overhead, 0.0);   // one placed packet: no span
}

// About 16 MB of a file is read, at least 5 s and at most 2 minutes of it.
TEST(Ffprobe, APacketSampleReadsAbout16MB) {
    EXPECT_EQ(packet_sample_seconds(1'400'000), 96);
    EXPECT_EQ(packet_sample_seconds(8'000'000), 17);
    EXPECT_EQ(packet_sample_seconds(60'000'000), 5);
    EXPECT_EQ(packet_sample_seconds(100'000), 120);
    EXPECT_EQ(packet_sample_seconds(0), 120);  // not known
}

// As measured on streams made at known rates: what ffprobe reports of a raw
// stream told to read it at a rate no stream has.
TEST(Ffprobe, ARawStreamsFrameRateIsOnlyWhatItsHeadersStore) {
    EXPECT_EQ(stored_frame_rate("hevc", 24000.0 / 1001), 24000.0 / 1001);
    EXPECT_EQ(stored_frame_rate("vvc", 60), 60);
    EXPECT_EQ(stored_frame_rate("mpeg2video", 25), 25);  // a real 25 is not taken for FFmpeg's guess
    // Reported doubled.
    EXPECT_EQ(stored_frame_rate("h264", 60), 30);
    EXPECT_EQ(stored_frame_rate("mpeg1video", 48000.0 / 1001), 24000.0 / 1001);
    // Stored by none: the rate it was told to read at, or the demuxer's ticks.
    EXPECT_FALSE(stored_frame_rate("av1", 1200000));
    EXPECT_FALSE(stored_frame_rate("hevc", 1200000));
    EXPECT_FALSE(stored_frame_rate("hevc", 1999));
    EXPECT_FALSE(stored_frame_rate("hevc", 0));
    // Not the stream's: H.263's clock, whatever rate it was made at; or a codec not shown to store one.
    EXPECT_FALSE(stored_frame_rate("h263", 30000.0 / 1001));
    EXPECT_FALSE(stored_frame_rate("mjpeg", 25));
}

// A run saved before the rate was looked for holds FFmpeg's guess at 25, which
// must not come back as the video's rate. One whose rate was known keeps it.
TEST(Ffprobe, ASavedRawStreamKeepsItsRateButNotFfmpegsGuess) {
    VideoInfo raw;
    raw.path = "clip.hevc";
    raw.format_name = "hevc";
    raw.nb_frames = 100;
    raw.fps = raw.nominal_fps = raw.average_fps = 25;
    raw.duration = 4;
    const VideoInfo guessed = video_from(video_json(raw));
    EXPECT_TRUE(guessed.frame_rate_unknown());
    EXPECT_EQ(guessed.fps, 0);
    EXPECT_EQ(guessed.duration, 0);

    raw.set_frame_rate(50);
    const VideoInfo known = video_from(video_json(raw));
    EXPECT_FALSE(known.frame_rate_unknown());
    EXPECT_EQ(known.fps, 50);
    EXPECT_EQ(known.duration, 2);
}

TEST(Ffprobe, SoftPulldownIsFoundByItsRepeatedFields) {
    VideoInfo dvd;
    dvd.path = "film.mpg";
    dvd.format_name = "mpeg";
    dvd.codec_name = "mpeg2video";
    dvd.nominal_fps = 60000.0 / 1001;  // its 3:2-spaced times, as ffprobe reads them
    dvd.average_fps = dvd.fps = 30000.0 / 1001;
    EXPECT_TRUE(may_have_soft_pulldown(dvd, "progressive"));
    VideoInfo phone = dvd;
    phone.codec_name = "h264";
    phone.nominal_fps = phone.average_fps = 30;
    EXPECT_FALSE(may_have_soft_pulldown(phone, "progressive"));  // never decoded for it
    EXPECT_TRUE(may_have_soft_pulldown(phone, "tt"));            // pic_struct pulldown reports a field order
    VideoInfo film = dvd;
    film.nominal_fps = film.average_fps = 24000.0 / 1001;
    EXPECT_FALSE(may_have_soft_pulldown(film, "progressive"));
    VideoInfo raw = dvd;
    raw.format_name = "mpegvideo";
    EXPECT_FALSE(may_have_soft_pulldown(raw, "progressive"));

    EXPECT_TRUE(lists_soft_pulldown("1,\r\n0,\n1\n0\n1,\n0\n1\n0\n"));
    EXPECT_TRUE(lists_soft_pulldown("0\n1\n0\n1\n0\n0\n1\n0\n1\n"));  // an edit among them
    EXPECT_FALSE(lists_soft_pulldown("0\n0\n0\n0\n0\n0\n0\n0\n"));    // video, or progressive film
    EXPECT_FALSE(lists_soft_pulldown("1\n0\n1\n0\n1\n"));             // too few to tell
    EXPECT_FALSE(lists_soft_pulldown("2\n0\n2\n0\n2\n0\n2\n0\n"));    // frame doubling
    EXPECT_FALSE(lists_soft_pulldown(""));

    EXPECT_TRUE(dvd.is_variable_frame_rate());
    dvd.fps = 24000.0 / 1001;
    dvd.soft_pulldown = true;
    EXPECT_FALSE(dvd.is_variable_frame_rate());
    EXPECT_EQ(video_from(video_json(dvd)), dvd);
}

TEST(Ffprobe, OnlyAFrameCountThatCanBeTrustedIsTaken) {
    EXPECT_EQ(
        trusted_frame_count_in(R"({"streams":[{"nb_frames":"48","tags":{}}],)"
                               R"("format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","tags":{"encoder":"Lavf63"}}})"),
        std::optional<long long>(48));
    EXPECT_EQ(trusted_frame_count_in(R"({"streams":[{"nb_frames":"239"}],"format":{"format_name":"avi","tags":{}}})"),
              std::nullopt);
    EXPECT_EQ(trusted_frame_count_in(R"({"streams":[{"tags":{"NUMBER_OF_FRAMES-eng":"200"}}],)"
                                     R"("format":{"format_name":"matroska,webm","tags":{"encoder":"libebml"}}})"),
              std::optional<long long>(200));
    EXPECT_EQ(trusted_frame_count_in(R"({"streams":[{"tags":{"NUMBER_OF_FRAMES":"200"}}],)"
                                     R"("format":{"format_name":"matroska,webm","tags":{"ENCODER":"Lavf63"}}})"),
              std::nullopt);
    EXPECT_EQ(trusted_frame_count_in(R"({"streams":[]})"), std::nullopt);
    EXPECT_EQ(trusted_frame_count_in("not json"), std::nullopt);
}

TEST(Ffprobe, PacketsWithoutATimeAreFramesOutsideMatroska) {
    EXPECT_EQ(shown_video_packets_in("packet,N/A,0,K__\r\npacket,N/A,1,___\r\npacket,N/A,2,___\r\nformat,avi\r\n"), 3);
    EXPECT_EQ(shown_video_packets_in("packet,N/A,N/A,K__\npacket,N/A,N/A,___\nformat,h264\n"), 2);
    EXPECT_EQ(shown_video_packets_in("packet,N/A,0,K__\npacket,1,1,___\npacket,2,2,___\npacket,N/A,3,___\n"
                                     "format,avi\n"),
              4);
    EXPECT_EQ(shown_video_packets_in("packet,N/A,N/A,___\npacket,N/A,N/A,___\npacket,0,N/A,K__\npacket,42,42,___\n"
                                     "format,\"matroska,webm\"\n"),
              2);
    EXPECT_EQ(shown_video_packets_in("packet,N/A,0,K__\npacket,42,42,___\npacket,N/A,83,___\n"
                                     "format,\"matroska,webm\"\n"),
              3);
    EXPECT_EQ(shown_video_packets_in("packet,-2,-2,_D_\npacket,0,0,K__\npacket,1,1,___\n"
                                     "format,\"mov,mp4,m4a,3gp,3g2,mj2\"\n"),
              2);
    EXPECT_EQ(shown_video_packets_in("format,avi\n"), 0);
}

TEST(Ffprobe, AStatedCountIsNotTrustedWhenItsFirstPacketsAreAllUnshown) {
    const std::string mp4 = "format,\"mov,mp4,m4a,3gp,3g2,mj2\"\n";
    EXPECT_EQ(stated_count_shown(240, "packet,-2,-3,_D_\npacket,-1,-2,_D_\npacket,0,-1,K__\n" + mp4), 238);
    std::string cut;
    for (int packet = 0; packet < 64; ++packet) {
        cut += "packet," + std::to_string(packet - 120) + "," + std::to_string(packet - 121) + ",_D_\n";
    }
    EXPECT_EQ(stated_count_shown(240, cut + mp4), std::nullopt);
    EXPECT_EQ(stated_count_shown(200, "packet,N/A,N/A,___\npacket,0,N/A,K__\nformat,\"matroska,webm\"\n"), 199);
}

}  // namespace
}  // namespace vml
