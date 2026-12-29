#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <limits>

#include "test_scopes.h"
#include "vmaf_v1_parts.h"
#include "vml/annex_b.h"
#include "vml/ffprobe.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/vmaf_v1_model_options.h"

namespace vml {
namespace {

TEST(GpuFrames, AnnexBStartCodesAreNeitherVvcLengthFieldsNorFreeBytes) {
    using Bytes = std::vector<std::uint8_t>;
    EXPECT_EQ(nal_length_size("vvc", Bytes{0, 0, 1, 0, 0x49, 0x80}), 0);
    EXPECT_EQ(nal_length_size("vvc", Bytes{0, 0, 0, 1, 0, 0x49, 0x80}), 0);
    const Bytes nal{2, 0x65, 0x80};
    const Bytes expected{0, 0, 0, 1, 0x65, 0x80};
    for (std::size_t room = 0; room < expected.size(); ++room) {
        Bytes out;
        EXPECT_FALSE(length_prefixed_to_annex_b(nal, 1, out, room)) << room;
        EXPECT_TRUE(out.empty()) << room;
    }
    Bytes out;
    EXPECT_TRUE(length_prefixed_to_annex_b(nal, 1, out, expected.size()));
    EXPECT_EQ(out, expected);
    EXPECT_FALSE(length_prefixed_to_annex_b(nal, 1, out, 2 * expected.size() - 1));
    EXPECT_EQ(out, expected);
}

TEST(NumberFormat, GroupsTheLargestNegativeMagnitudeWithoutNegatingIt) {
    EXPECT_EQ(with_thousands((std::numeric_limits<long long>::min)()), "-9,223,372,036,854,775,808");
}

TEST(Ffprobe, KeepsExactIntegerCountsAndRejectsValuesThatWouldWrap) {
    using Json = nlohmann::json;
    Json data = Json::parse(R"({"streams":[{"codec_type":"video","width":"4294967936","height":360,
        "nb_frames":9007199254740993,"tags":{"DURATION":"5124095576030431:01:00"}}],
        "format":{"duration":60}})");
    const auto probe = [&] { return video_info_from_probe("clip.mkv", data.dump()); };
    const auto video = probe();
    EXPECT_EQ(video.nb_frames, 9'007'199'254'740'993LL);
    EXPECT_EQ(video.width, 0);
    // The tag exceeds the container duration. Signed integer arithmetic would wrap to 44 s.
    EXPECT_EQ(video.duration, 60);
    for (const auto& invalid : Json::array({1ULL << 63, 1e80, -1e80})) {
        data["streams"][0]["nb_frames"] = invalid;
        EXPECT_EQ(probe().nb_frames, 0) << invalid;
    }
}

TEST(Ffprobe, TrackStatisticsMustFitBeforeConvertingBytesToBits) {
    using Json = nlohmann::json;
    constexpr long long bytes = 1LL << 61;
    Json data = Json::parse(R"({"streams":[{"codec_type":"video"}],
        "format":{"duration":16,"bit_rate":1000,"tags":{"ENCODER":"Lavf"}}})");
    data["format"]["size"] = bytes;
    data["streams"][0]["tags"]["NUMBER_OF_BYTES"] = bytes;
    const auto probe = [&] { return video_info_from_probe("clip.mkv", data.dump()); };
    const auto valid = probe();
    EXPECT_EQ(valid.stream_bytes, bytes);
    EXPECT_EQ(valid.bit_rate, bytes / 2);
    data["format"]["tags"]["ENCODER"] = "mkvmerge";
    data["format"]["size"] = bytes - 1;
    EXPECT_EQ(probe().stream_bytes, 0);
    data["streams"].push_back({{"codec_type", "audio"}, {"bit_rate", 1LL << 62}});
    data["streams"].push_back({{"codec_type", "audio"}, {"bit_rate", 1LL << 62}});
    const auto impossible = probe();
    EXPECT_EQ(impossible.bit_rate, 1000);
    EXPECT_TRUE(impossible.bit_rate_whole_file);
}

TEST(ModelOptions, MinimumSpeedBlockSizeUsesTheSamePrescaleSpellingAsTheExtractor) {
    using namespace v1_parts;
    const Options alias{{"ps", "0.5"}, {"psm", "bilinear"}};
    const Options full{{"speed_prescale", 0.5}, {"speed_prescale_method", "bilinear"}};
    const auto gpu = speed_gpu_options(alias);
    ASSERT_TRUE(gpu);
    EXPECT_EQ(gpu, speed_gpu_options(full));
    EXPECT_EQ(gpu->at(1), 0.5);
    EXPECT_EQ(gpu->at(2), 1.0);
    // 5 blocks x 16 samples require 80 chroma samples on both axes after prescaling.
    EXPECT_TRUE(speed_too_small(full, 320, 200));
    EXPECT_TRUE(speed_too_small(alias, 320, 200));
    EXPECT_FALSE(speed_too_small(full, 320, 320));
    EXPECT_FALSE(speed_gpu_options({{"ps", 1.0}, {"speed_prescale", 0.5}}));
    EXPECT_FALSE(speed_gpu_options({{"unsupported", true}}));
    EXPECT_THROW(speed_gpu_options({{"ps", "not a number"}}), VmafV1Error);
}

TEST(GpuVmaf, CustomSpeedPrescalesMustFitTheChromaGrid) {
    using Json = nlohmann::json;
    const test::Folder folder;
    Json dict;
    dict["feature_names"] = {v1_speed, v1_motion3, v1_cambi, v1_adm3};
    const auto refusal = [&](const Json& speed, int size) {
        dict["feature_opts_dicts"] = Json::array({speed, nullptr, nullptr, nullptr});
        const auto model = folder.write("custom.json", Json{{"model_dict", dict}}.dump());
        return vmaf_v1_size_refusal("path=" + platform::path_text(model), size, size);
    };
    // A 159-sample chroma plane scaled by half rounds up to the required 80.
    EXPECT_TRUE(refusal({{"ps", .5}}, 316));
    EXPECT_FALSE(refusal({{"ps", .5}}, 318));
    EXPECT_TRUE(refusal({{"ps", .5}, {"speed_prescale", 1}}, 1920));
    for (const auto& invalid : Json::array({0, -1, 1e-30, "nan", "inf", "invalid", nullptr})) {
        const auto reason = refusal({{"speed_prescale", invalid}}, 1920);
        ASSERT_TRUE(reason) << invalid;
        EXPECT_NE(reason->find("prescale"), std::string::npos);
    }
}

}  // namespace
}  // namespace vml
