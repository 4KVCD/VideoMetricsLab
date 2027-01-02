// How Video Compare's native playback probes a file (native_probe.h): never
// with FFmpeg's own VVC decoder, which crashes on a 4:0:0 video whose AFGS1
// film grain set has chroma.
#include "native_probe.h"

#include <gtest/gtest.h>

#include <QByteArray>
#include <QCryptographicHash>

#include <cstdint>
#include <memory>
#include <string>

#include "ffmpeg_api.h"
#include "lcevc_decoder.h"
#include "native_dav1d.h"
#ifdef _WIN32
#include "native_device.h"
#endif
#include "ffmpeg_runtime.h"

namespace vml::app {

namespace {

// The bundled FFmpeg libraries, loaded first (the app's calls into them load them by name only when first made);
// false, the test skipped, where they are not there (a macOS build without them)
bool ffmpeg_loaded() { return !load_ffmpeg_libraries().has_value(); }

bool lists(const std::string& whitelist, const std::string& name) {
    return ("," + whitelist + ",").find("," + name + ",") != std::string::npos;
}

}  // namespace

#ifdef _WIN32
TEST(NativeProbe, Vc1AndWmv3RequireAnAdvertisedVldProfile) {
    const GUID other[] = {D3D11_DECODER_PROFILE_H264_VLD_NOFGT, D3D11_DECODER_PROFILE_VC1_IDCT};
    EXPECT_FALSE(NativeDevice::has_vc1_profile({}));
    EXPECT_FALSE(NativeDevice::has_vc1_profile(other));
    for (const GUID profile : {D3D11_DECODER_PROFILE_VC1_D2010, D3D11_DECODER_PROFILE_VC1_VLD}) {
        const GUID supported[] = {other[0], profile};
        EXPECT_TRUE(NativeDevice::has_vc1_profile(supported));
    }
}
#endif

TEST(NativeProbe, EnhancementUsesVulkanOnlyWithWholeWordsInEachBaseRow) {
    using vml_lcevc::detail::vulkan_rows;
    EXPECT_FALSE(vulkan_rows(AV_PIX_FMT_YUV420P, 428));  // 854-wide AV1 after enhancement and crop
    EXPECT_TRUE(vulkan_rows(AV_PIX_FMT_YUV420P, 320));
    EXPECT_TRUE(vulkan_rows(AV_PIX_FMT_YUV420P10LE, 428));
    EXPECT_FALSE(vulkan_rows(AV_PIX_FMT_YUV422P10LE, 426));
    EXPECT_TRUE(vulkan_rows(AV_PIX_FMT_YUV444P, 428));
}

TEST(NativeProbe, AnEnhancementCannotBeAppliedToTheWrongPictureOrSurviveASeek) {
    vml_lcevc::Decoder decoder;
    AVPacket packet{};
    uint8_t byte = 1;
    AVPacketSideData side{};
    side.type = AV_PKT_DATA_LCEVC;
    side.data = &byte;
    side.size = 1;
    packet.side_data = &side;
    packet.side_data_elems = 1;
    decoder.packet(packet, 200, false);
    EXPECT_TRUE(decoder.pending());
    AVFrame frame{};
    frame.pts = 100;
    std::string why;
    EXPECT_FALSE(decoder.apply({}, frame, why, true));
    EXPECT_EQ(why, "Missing LCEVC enhancement data");
    EXPECT_TRUE(decoder.pending());
    decoder.reset();
    EXPECT_FALSE(decoder.pending());
    EXPECT_TRUE(decoder.apply({}, frame, why));
    EXPECT_FALSE(decoder.apply({}, frame, why, true));
}

TEST(NativeProbe, ListsEveryDecoderButFfmpegsOwnVvc) {
    if (!ffmpeg_loaded()) {
        GTEST_SKIP() << "the bundled FFmpeg libraries are not there";
    }
    const std::string& whitelist = probe_decoder_whitelist();
    EXPECT_FALSE(lists(whitelist, "vvc"));
    EXPECT_TRUE(lists(whitelist, "libvvdec"));
    EXPECT_TRUE(lists(whitelist, "hevc"));
    EXPECT_TRUE(lists(whitelist, "vc1"));
    EXPECT_TRUE(lists(whitelist, "wmv3"));
    EXPECT_TRUE(lists(whitelist, "aac"));
}

// FFmpeg's own decoder would crash in avformat_find_stream_info on this stream (tests/media/README.md); restricted,
// the probe reads it from its parser alone: its size, and no pixel format (no decoder ran)
TEST(NativeProbe, AMonochromeVvcWithChromaGrainProbesWithoutFfmpegsDecoder) {
    if (!ffmpeg_loaded()) {
        GTEST_SKIP() << "the bundled FFmpeg libraries are not there";
    }
    OwnedInput format;
    // Closed whatever the test ends on
    ASSERT_TRUE(open_media(format, std::string(VML_TEST_MEDIA_DIR) + "/vvc_gray_afgs1_chroma.266", AVIOInterruptCB{}));
    ASSERT_EQ(format->nb_streams, 1u);
    const AVCodecParameters* stream = format->streams[0]->codecpar;
    EXPECT_EQ(stream->codec_id, AV_CODEC_ID_VVC);
    EXPECT_EQ(stream->width, 64);
    EXPECT_EQ(stream->height, 64);
    EXPECT_EQ(stream->format, AV_PIX_FMT_NONE);
}

// What playback says of a file comes from how far its opening came
TEST(NativeProbe, AFileThatCannotBeOpenedSaysSo) {
    if (!ffmpeg_loaded()) {
        GTEST_SKIP() << "the bundled FFmpeg libraries are not there";
    }
    const auto opening_of = [](const std::string& name) {
        OwnedInput format;
        const MediaOpening opening = open_media(format, std::string(VML_TEST_MEDIA_DIR) + "/" + name, AVIOInterruptCB{});
        EXPECT_FALSE(format);
        return opening;
    };
    const MediaOpening missing = opening_of("no such file.mp4");
    EXPECT_EQ(missing.step, MediaOpening::Step::not_opened);
    EXPECT_EQ(missing.error, AVERROR(ENOENT));
    const MediaOpening no_video = opening_of("README.md");
    EXPECT_EQ(no_video.step, MediaOpening::Step::not_opened);
    EXPECT_EQ(no_video.error, AVERROR_INVALIDDATA);
}

// A single 64x64 grey keyframe encoded with libaom film-grain-test=1.
// The expected visible I420 bytes were hashed after ordinary libdav1d decoding.
TEST(NativeDav1d, GrainIsAppliedOnlyWhenPreparingThePictureForDisplay) {
    if (!ffmpeg_loaded() || Dav1dVideo::unavailable()) {
        GTEST_SKIP() << "the bundled playback libraries are not there";
    }
    QByteArray obu = QByteArray::fromHex(
        "12000a0a00000002afff9b5f2018327a1000c000000280003615fc2000331043205340615071108700a520c330e32101"
        "611f513d6165708100014401c583c685a8869a086a8a8d0910001c603850426050686c607a708970a9b0e80804680808"
        "034e455804dd280804f8080805c9662805a87a7808051808080619f6780608d1c8f7c00972e00d9009ac");
    AVPacket packet{};
    packet.data = reinterpret_cast<std::uint8_t*>(obu.data());
    packet.size = static_cast<int>(obu.size());
    packet.pts = 123;
    const auto hash = [](const AVFrame& frame) {
        QCryptographicHash digest(QCryptographicHash::Sha256);
        for (int plane = 0; plane < 3; ++plane) {
            const int size = plane == 0 ? 64 : 32;
            for (int y = 0; y < size; ++y) {
                const auto* row = frame.data[plane] + y * frame.linesize[plane];
                digest.addData(QByteArrayView(reinterpret_cast<const char*>(row), size));
            }
        }
        return digest.result().toHex();
    };
    QByteArray plain;
    for (const bool grain : {false, true}) {
        Dav1dVideo decoder(AVCodecParameters{}, grain);
        AVFrame frame{};
        ASSERT_EQ(decoder.send(&packet), 0);
        ASSERT_EQ(decoder.send(nullptr), 0);
        ASSERT_EQ(decoder.receive(&frame), 0);
        ASSERT_EQ(frame.format, AV_PIX_FMT_YUV420P);
        ASSERT_EQ(frame.width, 64);
        ASSERT_EQ(frame.height, 64);
        if (!grain) {
            plain = hash(frame);
        }
        EXPECT_EQ(hash(frame), plain);
        ASSERT_EQ(decoder.prepare_for_display(&frame), 0);
        EXPECT_EQ(frame.pts, 123);
        if (grain) {
            EXPECT_NE(hash(frame), plain);
            EXPECT_EQ(hash(frame), QByteArray("0da92664ca6cdd9b2b16c98a2ff7bce4b8f05ad050a356636b6f16fc5e3d61b1"));
        } else {
            EXPECT_EQ(hash(frame), plain);
        }
        decoder.release();
        decoder.flush();
    }
}

}  // namespace vml::app
