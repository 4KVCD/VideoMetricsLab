// The app's own decoding of videos (gpu_frames.h) held to decoding.json: the plans, FFmpeg's command and the choice of
// decoders on every system; and, where the PC has a decoder, its pictures against FFmpeg's decoding, and VMAF on the
// GPU from them against VMAF from FFmpeg's frames.
#include "vml/gpu_frames.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bitstream.h"
#include "framecrc_listing.h"
#include "packet_reader.h"
#include "reference.h"
#include "test_scopes.h"
#include "vml/append.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_detect.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_vmaf.h"
#include "vml/keyframe_listing.h"
#include "vml/pair_pass.h"
#include "vml/temp_files.h"

namespace vml {
namespace {

using Json = nlohmann::json;

// VML_SOFTWARE_DECODE as a test sets it, put back as it was.
class SoftwareDecode : public test::ScopedVariable {
public:
    explicit SoftwareDecode(const std::string& value)
        : test::ScopedVariable(std::string(software_decode_variable), value) {}
};

// The units of a damaged or cut packet: one counts when two of its bytes are left before the zeros that end it. Read by
// the two bytes after its start code alone, the zeros of the next start code would be a VVC slice of type 0.
TEST(Bitstream, AUnitIsReadOnlyWhereTwoBytesOfItAreLeft) {
    using namespace bitstream;
    struct Case {
        std::vector<std::uint8_t> packet;
        std::vector<std::pair<std::size_t, int>> units;  // where each one's header is, and its type
        std::size_t last_size;                           // of the last one, without the zeros after it
    };
    constexpr std::uint8_t cra = 9 << 3 | 1;
    const std::vector<Case> cases{
        {{}, {}, 0},
        {{0, 0, 1}, {}, 0},
        {{0, 0, 1, 0}, {}, 0},
        {{0, 0, 1, 0, cra}, {{3, 9}}, 2},
        {{0xFF, 0, 0, 0, 1, 0, cra, 0x80, 0, 0}, {{5, 9}}, 3},
        {{0, 0, 1, 0, cra, 0, 0, 1, 1, cra, 5}, {{3, 9}, {8, 9}}, 3},
        {{0, 0, 1, 0, 0, 1, 0, cra}, {{6, 9}}, 2},           // a start code right after another
        {{0, 0, 1, 0, 0, 0, 1, 0, cra, 5}, {{7, 9}}, 3},     // a 4-byte one
        {{0, 0, 1, 7, 0, 0, 1, 0, cra}, {{7, 9}}, 2},        // one byte, then the next
        {{0, 0, 1, 0, cra, 0, 0, 1, 0, 0, 0}, {{3, 9}}, 2},  // only zeros to the end
        {{0, 0, 1, 0, 0, 5}, {{3, 0}}, 3},
    };
    for (const Case& one : cases) {
        std::vector<std::pair<std::size_t, int>> units;
        std::size_t size = 0;
        for_each_nal_unit(one.packet, NalCodec::vvc, [&](const NalUnit& unit) {
            units.emplace_back(unit.at, unit.type);
            size = unit_bytes(one.packet, unit).size();
            return true;
        });
        EXPECT_EQ(units, one.units) << ::testing::PrintToString(one.packet);
        EXPECT_EQ(size, one.last_size) << ::testing::PrintToString(one.packet);
    }
    int seen = 0;
    for_each_nal_unit(cases[5].packet, NalCodec::vvc, [&](const NalUnit&) { return ++seen < 1; });
    EXPECT_EQ(seen, 1);  // no more once told to stop
}

// vml-cli inspect's keyframe kinds, by each codec's NAL types: the first slice's, past parameter sets and SEI.
TEST(GpuFrames, KeyframesAreToldByTheirCodecsNalTypes) {
    const std::vector<std::uint8_t> sps_then_idr{0, 0, 0, 1, 0x67, 0x64, 0x80, 0, 0, 0, 1, 0x65, 0x88, 0x80};
    EXPECT_EQ(keyframe_kind("h264", sps_then_idr), "idr");
    const std::vector<std::uint8_t> recovery{0, 0, 0, 1, 0x06, 0x06, 0x01, 0xC0, 0x80,  // exact recovery point
                                             0, 0, 0, 1, 0x41, 0x88, 0x80};           // then an I slice
    EXPECT_EQ(keyframe_kind("h264", recovery), "recovery_point");
    EXPECT_EQ(keyframe_kind("h264", {0, 0, 0, 1, 0x41, 0x88, 0x80}), "other");  // an I picture, no recovery point
    // HEVC: the type in the header's first byte, after a VPS (type 32).
    const auto hevc = [](std::uint8_t type) {
        return std::vector<std::uint8_t>{0, 0, 0, 1, 0x40, 0x01, 0x0C, 0, 0, 1, static_cast<std::uint8_t>(type << 1),
                                         0x01, 0xAF};
    };
    EXPECT_EQ(keyframe_kind("hevc", hevc(19)), "idr");
    EXPECT_EQ(keyframe_kind("hevc", hevc(21)), "cra");
    EXPECT_EQ(keyframe_kind("hevc", hevc(16)), "bla");
    EXPECT_EQ(keyframe_kind("hevc", hevc(20)), "idr");
    EXPECT_EQ(keyframe_kind("hevc", hevc(1)), "other");
    EXPECT_EQ(keyframe_kind("hevc", hevc(22)), "other");  // reserved IRAP types
    EXPECT_EQ(keyframe_kind("hevc", hevc(23)), "other");
    // VVC: the type in the header's second byte.
    const auto vvc = [](std::uint8_t type) {
        return std::vector<std::uint8_t>{0, 0, 1, 0x00, static_cast<std::uint8_t>((type << 3) | 1), 0x80};
    };
    EXPECT_EQ(keyframe_kind("vvc", vvc(8)), "idr");
    EXPECT_EQ(keyframe_kind("vvc", vvc(9)), "cra");
    EXPECT_EQ(keyframe_kind("vvc", vvc(7)), "idr");
    EXPECT_EQ(keyframe_kind("vvc", vvc(10)), "gdr");
    EXPECT_EQ(keyframe_kind("vvc", vvc(11)), "other");  // reserved IRAP type
    EXPECT_EQ(keyframe_kind("av1", {0x12, 0x00}), "keyframe");  // only its container flags it
}

// A line of FFmpeg's framecrc listing, as its readers get it: a packet's fields, its flags wherever they stand before
// its side data, and the time base. A last line cut short says nothing, wherever it was cut.
TEST(FramecrcListing, APacketsLineIsReadWholeOrNotAtAll) {
    const auto packet = framecrc::packet_of("0,        -83,          0,       42,    11823, 0x9d3cfe1a\r");
    ASSERT_TRUE(packet);
    EXPECT_EQ(packet->dts, "-83");
    EXPECT_EQ(packet->pts, "0");
    EXPECT_EQ(packet->duration, "42");
    EXPECT_EQ(packet->size, "11823");
    EXPECT_FALSE(packet->flags);
    const auto flagged = framecrc::packet_of("0, 1, 2, 3, 4, 0x1, F=0x5, S=1,       12, 0x2");
    ASSERT_TRUE(flagged && flagged->flags);
    EXPECT_EQ(framecrc::hex_int(*flagged->flags), 5);
    for (const char* refused : {"", "0", "0, 1, 2, 3, 4", "1, 1, 2, 3, 4, 0x1", "#tb 0: 1/1000", "#codec_id 0: hevc"}) {
        EXPECT_FALSE(framecrc::packet_of(refused)) << refused;
    }
    const std::string whole = "#tb 0: 1/1000\n0, 0, 0, 42, 900, 0x1\n";
    const std::string last = "0, 42, 42, 42, 80, 0x2, F=0x0\n";
    for (std::size_t size = 0; size <= last.size(); ++size) {
        std::istringstream lines(whole + last.substr(0, size));
        int packets = 0;
        for (std::string line; framecrc::next_line(lines, line);) {
            packets += framecrc::packet_of(line) ? 1 : 0;
        }
        EXPECT_EQ(packets, size == last.size() ? 2 : 1) << "its last line cut after " << size;
    }
    const auto time_base = framecrc::time_base_of("#tb 0: 1/90000");
    ASSERT_TRUE(time_base);
    EXPECT_EQ(time_base->first, "1");
    EXPECT_EQ(time_base->second, "90000");
    EXPECT_FALSE(framecrc::time_base_of("#tb 1: 1/90000"));
    EXPECT_FALSE(framecrc::time_base_of("#sar 0: 1/1"));
}

// Which files' pictures cannot be matched to their packets' times: a stream copy that left them broken.
TEST(GpuFrames, OnlyATimeRepeatedBesideAMissingOneIsABrokenFiles) {
    EXPECT_TRUE(times_repeat_beside_a_gap({626, 627, 627, 627, 669, 711, 753, 1960}));
    EXPECT_TRUE(times_repeat_beside_a_gap({0, 80, 40, 80, 160, 200}));       // in decoding order
    EXPECT_FALSE(times_repeat_beside_a_gap({0, 0, 40, 40, 80, 80, 120}));    // two fields of each picture
    EXPECT_FALSE(times_repeat_beside_a_gap({0, 40, 200, 240, 280, 1000}));   // a variable frame rate
    EXPECT_FALSE(times_repeat_beside_a_gap({0, 0, 40}));                     // too few to say
    EXPECT_FALSE(times_repeat_beside_a_gap({}));
}

// FFmpeg's keyframes, split from its output by the framecrc listing's sizes and timed by its time base.
TEST(GpuFrames, KeyframesAreSplitByTheirListedSizes) {
    const std::string listing = "#tb 0: 1/1000\n#media_type 0: video\n"
                                "0,        -83,          0,       42,        7, 0x1\n"
                                "0,       1960,       2002,       42,        7, 0x2\n";
    std::string packets;
    for (const std::uint8_t byte : std::vector<std::uint8_t>{0, 0, 0, 1, 0x65, 0x88, 0x80,
                                                             0, 0, 0, 1, 0x41, 0x88, 0x80}) {
        packets.push_back(static_cast<char>(byte));
    }
    const std::optional<std::vector<ListedKeyframe>> found = keyframes_from_listing(listing, packets, "h264");
    ASSERT_TRUE(found);
    ASSERT_EQ(found->size(), 2u);
    EXPECT_EQ((*found)[0].kind, "idr");
    EXPECT_EQ((*found)[0].time, 0.0);
    EXPECT_EQ((*found)[1].kind, "other");
    EXPECT_EQ((*found)[1].time, 2.002);
    // Bytes the listing does not account for (a pipe that changed them): nothing, not a wrong split.
    EXPECT_FALSE(keyframes_from_listing(listing, packets + "\n", "h264"));
    EXPECT_FALSE(keyframes_from_listing(listing, packets.substr(1), "h264"));
    // A codec without NAL units: the listing alone, no bytes; a packet with no presentation time timed by its
    // decoding time (an MPEG-2 stream's).
    const std::string mpeg2 = "#tb 0: 1/90000\n0,       3600, -9223372036854775808,     3003,    42000, 0x1\n";
    const std::optional<std::vector<ListedKeyframe>> listed = keyframes_from_listing(mpeg2, "", "mpeg2video");
    ASSERT_TRUE(listed);
    ASSERT_EQ(listed->size(), 1u);
    EXPECT_EQ((*listed)[0].kind, "keyframe");
    EXPECT_EQ((*listed)[0].time, 0.04);
}

// A Blu-ray's H.264 keyframes are I pictures with a recovery point, not IDR pictures: a seek may start at one
// where its recovery point says the pictures from it on in output order decode exactly (recovery_frame_cnt 0,
// exact_match_flag 1, broken_link_flag 0), and at no other non-IDR picture.
TEST(GpuFrames, H264OpensCleanlyAtAnIdrOrAnExactRecoveryPoint) {
    // An SEI holding one recovery point (payload type 6, one byte of bits), then an I slice (type 7).
    const auto packet = [](std::uint8_t recovery_bits, std::uint8_t slice) {
        return std::vector<std::uint8_t>{0, 0, 0, 1, 0x06, 0x06, 0x01, recovery_bits, 0x80,
                                         0, 0, 0, 1, 0x41, slice, 0x80};
    };
    constexpr std::uint8_t i_slice = 0x88;  // first_mb_in_slice 0, slice_type 7 (I)
    constexpr std::uint8_t p_slice = 0x98;  // slice_type 5 (P)
    // Bits: recovery_frame_cnt (ue), exact_match_flag, broken_link_flag, changing_slice_group_idc (2).
    constexpr std::uint8_t exact = 0xC0;          // 1 1 0 00: 0 frames, exact, unbroken
    constexpr std::uint8_t approximate = 0x80;    // 1 0 0 00: not exact
    constexpr std::uint8_t one_frame = 0x50;      // 010 1 0 00: recovered a frame later
    constexpr std::uint8_t broken = 0xE0;         // 1 1 1 00: broken link
    EXPECT_TRUE(h264_exact_recovery_point(packet(exact, i_slice)));
    EXPECT_TRUE(h264_opens_cleanly(packet(exact, i_slice)));
    EXPECT_FALSE(h264_opens_cleanly(packet(approximate, i_slice)));
    EXPECT_FALSE(h264_opens_cleanly(packet(one_frame, i_slice)));
    EXPECT_FALSE(h264_opens_cleanly(packet(broken, i_slice)));
    EXPECT_FALSE(h264_opens_cleanly(packet(exact, p_slice)));  // a recovery point on a P picture: not here
    const std::vector<std::uint8_t> idr{0, 0, 0, 1, 0x65, 0x88, 0x80};
    EXPECT_TRUE(h264_opens_cleanly(idr));
    const std::vector<std::uint8_t> bare_i{0, 0, 0, 1, 0x41, i_slice, 0x80};
    EXPECT_FALSE(h264_opens_cleanly(bare_i));  // an I picture with no recovery point
    EXPECT_TRUE(h264_i_picture(bare_i));
    EXPECT_TRUE(h264_i_picture(idr));
    EXPECT_FALSE(h264_i_picture(packet(exact, p_slice)));
    // An IDR picture by its first slice, its units after start codes or after their lengths, an SEI first.
    EXPECT_TRUE(h264_idr_picture(idr, 0));
    EXPECT_FALSE(h264_idr_picture(packet(exact, i_slice), 0));
    EXPECT_TRUE(h264_idr_picture(std::vector<std::uint8_t>{0, 0, 0, 2, 0x06, 0x80, 0, 0, 0, 2, 0x65, 0x88}, 4));
    EXPECT_TRUE(h264_idr_picture(std::vector<std::uint8_t>{0, 2, 0x06, 0x80, 0, 2, 0x65, 0x88}, 2));
    EXPECT_FALSE(h264_idr_picture(std::vector<std::uint8_t>{0, 0, 0, 2, 0x06, 0x80, 0, 0, 0, 2, 0x41, 0x88}, 4));
    EXPECT_FALSE(h264_idr_picture(std::vector<std::uint8_t>{0, 0, 0, 9, 0x65, 0x88}, 4));  // cut short
    // What comes before the picture, where an SPS does.
    const std::vector<std::uint8_t> with_sets{0, 0, 1, 0x67, 0x64, 0, 0, 1, 0x68, 0xEE, 0, 0, 1, 0x65, 0x88, 0x80};
    EXPECT_EQ(h264_sets_before_picture(with_sets).size(), 10u);
    EXPECT_TRUE(h264_sets_before_picture(idr).empty());
    // An SEI byte that needs emulation prevention (00 00 03) is read without it.
    // (another message first, of 3 bytes 00 00 01, written 00 00 03 01)
    const std::vector<std::uint8_t> escaped{0, 0, 0, 1, 0x06, 0x05, 0x03, 0x00, 0x00, 0x03, 0x01, 0x06, 0x01,
                                            exact, 0x80, 0, 0, 0, 1, 0x41, i_slice, 0x80};
    EXPECT_TRUE(h264_opens_cleanly(escaped));
}

// After a seek to an H.264 I picture with a recovery point, its leading pictures (fed after it, stamped
// before it) may never come out: FFmpeg's decoder and the GPU's drop them. The checks let them be missing, check
// any that come, and still fail a picture that is not optional going missing.
TEST(GpuFrames, LeadingPicturesAfterARecoveryPointMayBeDropped) {
    PictureChecks dropped("the decoder");
    dropped.fed(100, false);        // the I picture
    dropped.fed(60, false, true);   // its leading pictures
    dropped.fed(80, false, true);
    dropped.fed(140, false);
    dropped.fed(120, false);
    EXPECT_NO_THROW(dropped.take(100));
    EXPECT_NO_THROW(dropped.take(120));
    EXPECT_NO_THROW(dropped.take(140));
    EXPECT_NO_THROW(dropped.check_end());

    PictureChecks given("the decoder");  // the decoder gives them: checked as any other
    given.fed(100, false);
    given.fed(60, false, true);
    given.fed(80, false, true);
    EXPECT_NO_THROW(given.take(60));
    EXPECT_NO_THROW(given.take(80));
    EXPECT_NO_THROW(given.take(100));
    EXPECT_NO_THROW(given.check_end());

    PictureChecks missing("the decoder");  // a picture not optional, missing: as before
    missing.fed(100, false);
    missing.fed(60, false);
    EXPECT_THROW(missing.take(100), GpuDecodeFailedError);
}

TEST(GpuFrames, PlansAsThePythonAppDoes) {
    const Json reference = test::load_reference("decoding.json");
    ASSERT_FALSE(reference["plans"].empty());
    for (const Json& item : reference["plans"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        VideoInfo info;
        info.path = "video.mkv";
        info.codec_name = item["codec_name"].get<std::string>();
        info.pix_fmt = item["pix_fmt"].get<std::string>();
        info.width = item["width"].get<int>();
        info.height = item["height"].get<int>();
        std::optional<CropBox> crop;
        if (!item["crop"].is_null()) {
            const std::vector<int> box = item["crop"].get<std::vector<int>>();
            crop = CropBox{box[0], box[1], box[2], box[3]};
        }
        std::optional<std::pair<int, int>> size;
        if (!item["size"].is_null()) {
            size = std::pair(item["size"][0].get<int>(), item["size"][1].get<int>());
        }
        const auto plan = [&] {
            return plan_decode(info, crop, item["shift"].get<int>(), item["luma_only"].get<bool>(), size,
                               item["algorithm"].get<std::string>());
        };
        if (item.contains("error")) {
            try {
                plan();
                ADD_FAILURE() << "planned to decode it in the app";
            } catch (const GpuDecodeUnavailableError& error) {
                EXPECT_EQ(error.what(), item["error"].get<std::string>());
            }
            continue;
        }
        const DecodePlan made = plan();
        const Json& expected = item["plan"];
        EXPECT_EQ(made.codec, expected["codec"].get<std::string>());
        EXPECT_EQ(made.bit_depth, expected["bit_depth"].get<int>());
        EXPECT_EQ(made.width, expected["width"].get<int>());
        EXPECT_EQ(made.height, expected["height"].get<int>());
        EXPECT_EQ((std::vector<int>{made.crop_x, made.crop_y, made.crop_w, made.crop_h}),
                  expected["crop"].get<std::vector<int>>());
        EXPECT_EQ(made.shift, expected["shift"].get<int>());
        EXPECT_EQ(made.luma_only, expected["luma_only"].get<bool>());
        EXPECT_EQ((std::vector<int>{made.out_w, made.out_h}), expected["out"].get<std::vector<int>>());
        EXPECT_EQ(made.scaler, expected["scaler"].get<std::string>());
        EXPECT_EQ(made.scaled(), expected["scaled"].get<bool>());
        EXPECT_EQ(made.frame_bytes(), expected["frame_bytes"].get<std::size_t>());
    }
}

// The pictures read where the software decoder holds them are those its
// download would only copy, and its planes are those of the packed frame it
// would download.
TEST(GpuFrames, OnlyTheSoftwareDecoderLendsThePicturesItWouldOnlyCopy) {
    DecodePlan plan;
    plan.codec = "vvc";
    plan.bit_depth = 10;
    plan.width = plan.crop_w = 1919;
    plan.height = plan.crop_h = 1079;
    plan.shift = 6;
    EXPECT_TRUE(can_lend_planes(plan, software_decoder));
    EXPECT_EQ(PackedFrame(plan.crop_w, plan.crop_h, plan.bit_depth).bytes(), plan.frame_bytes());
    for (const std::string_view backend : {"nvidia", "intel", "amd"}) {
        EXPECT_FALSE(can_lend_planes(plan, backend)) << backend;
    }
    DecodePlan moved = plan;  // samples moved to the top bits (P016's layout)
    moved.shift = 0;
    EXPECT_FALSE(can_lend_planes(moved, software_decoder));
    DecodePlan scaled = plan;
    scaled.out_w = 1280;
    scaled.out_h = 720;
    EXPECT_FALSE(can_lend_planes(scaled, software_decoder));
    DecodePlan eight = plan;
    eight.bit_depth = 8;
    eight.shift = 0;
    EXPECT_TRUE(can_lend_planes(eight, software_decoder));
    eight.widen = widen_shift;
    EXPECT_FALSE(can_lend_planes(eight, software_decoder));
}

// In a 12-bit comparison the 12-bit video is lent as it is. The other's 10-bit pictures reach a scorer only through
// the downloads, which raise them: lent or handed over, they would be scored four times too dark.
TEST(GpuFrames, PicturesToBeRaisedToTwelveBitsAreNeitherLentNorHandedOver) {
    VideoInfo info;
    info.path = "encode.mkv";
    info.format_name = "matroska,webm";
    info.codec_name = "hevc";
    info.width = 1920;
    info.height = 1080;
    const auto planned = [&info](const char* pix_fmt, std::string_view decoder, bool luma_only = false,
                                 std::pair<int, int> size = {1920, 1080}) {
        info.pix_fmt = pix_fmt;
        return plan_at_depth(info, std::nullopt, size, 12, luma_only, "bicubic", decoder);
    };
    const DecodePlan twelve = planned("yuv420p12le", software_decoder);
    EXPECT_FALSE(twelve.raised_to_12);
    EXPECT_TRUE(can_lend_planes(twelve, software_decoder));
    for (const char* pix_fmt : {"yuv420p", "yuv420p10le"}) {
        const DecodePlan raised = planned(pix_fmt, nvidia_decoder);
        EXPECT_TRUE(raised.raised_to_12) << pix_fmt;
        EXPECT_EQ(raised.frame_bytes(), twelve.frame_bytes()) << pix_fmt;
        EXPECT_FALSE(can_hand_over(raised, nvidia_decoder)) << pix_fmt;
        EXPECT_FALSE(can_lend_planes(raised, software_decoder)) << pix_fmt;
    }
    EXPECT_FALSE(planned("yuv420p10le", apple_decoder).raised_to_12);  // VideoToolbox gives 12 bits itself
    // FFmpeg converts these straight to 12 bits, which rounds differently.
    EXPECT_THROW(planned("yuv420p10le", nvidia_decoder, true, {1280, 720}), GpuDecodeUnavailableError);
    EXPECT_THROW(planned("yuv422p10le", nvidia_decoder), GpuDecodeUnavailableError);
    EXPECT_NO_THROW(planned("yuv422p10le", nvidia_decoder, true));
    info.color_range = "pc";
    EXPECT_THROW(planned("yuv420p", nvidia_decoder, true), GpuDecodeUnavailableError);
}

// AMD's decoders (AMF, and Windows' own) decode on the adapter D3D11VA does
// (the GPU chosen where it is an AMD one): given none, they would open the
// first AMD GPU DirectX lists, which on a PC with two may be the one the
// choice keeps free. NVIDIA's decodes on CUDA's number for the GPU chosen
// (chosen_cuda_device): CUDA's first where none is chosen.
TEST(GpuFrames, AmdsDecodersDecodeOnTheAdapterD3d11vaDoes) {
    use_d3d11va_adapter(2);
    const int amf = decoder_device(amd_decoder, 0);
    const int windows = decoder_device(media_foundation_decoder, 0);
    const std::optional<std::string> before = chosen_gpu();
    choose_gpu(std::nullopt);
    const int nvidia = decoder_device(nvidia_decoder, 1);
    choose_gpu(before);
    use_d3d11va_adapter(std::nullopt);
    EXPECT_EQ(amf, 2);
    EXPECT_EQ(windows, 2);
    EXPECT_EQ(nvidia, 0);
    EXPECT_EQ(decoder_device(amd_decoder, 0), -1);  // none named: the first AMD GPU
}

// vvdec-vulkan takes a VVC video it can hand over as it is: not another codec,
// not scaled or widened, and with no grain added but H.274's, which its
// hand-over adds (AFGS1's it cannot).
TEST(GpuFrames, VvdecVulkanTakesUnchangedVvcWithH274GrainOnly) {
    DecodePlan plan;
    plan.codec = "vvc";
    plan.bit_depth = 10;
    plan.width = plan.crop_w = 1920;
    plan.height = plan.crop_h = 1080;
    EXPECT_TRUE(vvdec_takes(plan));
    DecodePlan hevc = plan;
    hevc.codec = "hevc";
    EXPECT_FALSE(vvdec_takes(hevc));
    DecodePlan scaled = plan;
    scaled.out_w = 1280;
    scaled.out_h = 720;
    EXPECT_FALSE(vvdec_takes(scaled));
    DecodePlan widened = plan;
    widened.bit_depth = 8;
    widened.widen = widen_shift;
    EXPECT_FALSE(vvdec_takes(widened));
    DecodePlan grain = plan;
    grain.film_grain = 1;
    grain.film_grain_kinds = film_grain_h274 | film_grain_h274_model_1;
    EXPECT_TRUE(vvdec_takes(grain));
    grain.film_grain_kinds = film_grain_afgs1;
    EXPECT_FALSE(vvdec_takes(grain));
    grain.film_grain = 0;  // AFGS1 left out
    EXPECT_TRUE(vvdec_takes(grain));
}

// vvdec-vulkan decodes each VVC video it is chosen for, whatever reads the
// pictures: CPU metrics beside VMAF, or a VVC reference, take them through
// host memory; only a VVC test video alone beside another decoder's
// reference is handed over to Vulkan VMAF on the GPU.
TEST(GpuFrames, VvdecVulkanDecodesEveryVvcVideoAndHandsOverOnlyALoneTestVideo) {
    const VvdecUse test_alone = vvdec_use(true, false, false);
    EXPECT_TRUE(test_alone.test && test_alone.mixed);
    const VvdecUse beside = vvdec_use(true, false, true);
    EXPECT_TRUE(beside.test);
    EXPECT_FALSE(beside.mixed);
    const VvdecUse reference = vvdec_use(false, true, false);
    EXPECT_TRUE(reference.reference && reference.any());
    EXPECT_FALSE(reference.mixed);
    const VvdecUse both = vvdec_use(true, true, false);
    EXPECT_TRUE(both.test && both.reference);
    EXPECT_FALSE(both.mixed);
    EXPECT_FALSE(vvdec_use(false, false, true).any());
}

TEST(GpuFrames, CopiesThePacketsWithThePythonAppsCommand) {
    const Json reference = test::load_reference("decoding.json");
    ASSERT_FALSE(reference["packet_commands"].empty());
    for (const auto& [codec, expected] : reference["packet_commands"].items()) {
        SCOPED_TRACE(codec);
        std::vector<std::string> command = packet_reader_command("<ffmpeg>", "video.mkv", codec, "<listing>");
        for (std::string& part : command) {
            if (part == input_path("video.mkv")) {
                part = "<video>";
            }
        }
        EXPECT_EQ(command, expected.get<std::vector<std::string>>());
    }
}

// What an H.264 stream cut at a recovery point is given before its first
// packet: the configuration's SPS and PPS with start codes.
TEST(GpuFrames, TakesTheParameterSetsOutOfAnAvccRecord) {
    // avcC: version, profile, compatibility, level, length size; 1 SPS of 3
    // bytes; 2 PPS of 2 and 1 bytes.
    const std::vector<unsigned char> avcc = {1,    0x64, 0,    0x28, 0xFF, 0xE1, 0, 3, 0x67, 0x64, 0x28,
                                             2,    0,    2,    0x68, 0xEE, 0,    1, 0x68};
    const std::vector<unsigned char> expected = {0, 0, 0, 1, 0x67, 0x64, 0x28, 0, 0, 0, 1,
                                                 0x68, 0xEE, 0, 0, 0, 1, 0x68};
    EXPECT_EQ(h264_parameter_sets(avcc), expected);
    // Annex B extradata (a raw stream's) is given as it is.
    EXPECT_EQ(h264_parameter_sets(expected), expected);
    // A record cut short, or none, gives nothing rather than half of it.
    EXPECT_TRUE(h264_parameter_sets({avcc.begin(), avcc.end() - 1}).empty());
    EXPECT_TRUE(h264_parameter_sets({}).empty());
}

// The copy of the configuration FFmpeg's hevc_mp4toannexb puts before a
// random access picture, found by the size and Adler-32 the packet listing
// gives, so that the stream's own newer parameter sets are not replaced.
TEST(GpuFrames, FindsTheConfigurationTheFilterInserted) {
    const auto unit = [](std::vector<std::uint8_t> body) {  // after a 4-byte start code, as the filter writes
        body.insert(body.begin(), {0, 0, 0, 1});
        return body;
    };
    const auto adler32 = [](const std::vector<std::uint8_t>& data) {  // as FFmpeg's framecrc: from 0, not 1
        std::uint32_t a = 0, b = 0;
        for (const std::uint8_t byte : data) {
            a = (a + byte) % 65521;
            b = (b + a) % 65521;
        }
        return (b << 16) | a;
    };
    // HEVC unit types (first header byte = type << 1): SEI 39, VPS 32, SPS 33, PPS 34, CRA 21, trailing 1.
    const std::vector<std::uint8_t> sei = unit({39 << 1, 1, 5}), vps = unit({32 << 1, 1, 7}),
                                    sps = unit({33 << 1, 1, 8}), pps = unit({34 << 1, 1, 9}),
                                    cra = unit({21 << 1, 1, 0xAF, 0x80}), trailing = unit({1 << 1, 1, 0x80});
    std::vector<std::uint8_t> configuration = vps;
    append(configuration, sps);
    append(configuration, pps);
    std::vector<std::uint8_t> packet = sei;
    append(packet, configuration);
    append(packet, cra);
    const auto found = find_inserted_configuration(packet, "hevc", configuration.size(), adler32(configuration));
    ASSERT_TRUE(found);
    EXPECT_EQ(found->first, sei.size());
    EXPECT_EQ(found->second, sei.size() + configuration.size());
    // Not where the checksum differs (the stream's own, newer parameter sets),
    // nor in a packet whose first slice is another picture's.
    EXPECT_FALSE(find_inserted_configuration(packet, "hevc", configuration.size(), adler32(configuration) + 1));
    // A start code with nothing after it ends the copy too: the copy would stay in otherwise.
    std::vector<std::uint8_t> then_nothing = configuration;
    append(then_nothing, std::vector<std::uint8_t>{0, 0, 1});
    append(then_nothing, cra);
    const auto before_nothing =
        find_inserted_configuration(then_nothing, "hevc", configuration.size(), adler32(configuration));
    ASSERT_TRUE(before_nothing);
    EXPECT_EQ(before_nothing->second, configuration.size());
    // So does one after a copy whose last byte is a zero.
    std::vector<std::uint8_t> ends_in_zero = configuration;
    ends_in_zero.push_back(0);
    const std::uint32_t its_adler = adler32(ends_in_zero);
    const std::size_t its_size = ends_in_zero.size();
    append(ends_in_zero, cra);
    const auto after_zero = find_inserted_configuration(ends_in_zero, "hevc", its_size, its_adler);
    ASSERT_TRUE(after_zero);
    EXPECT_EQ(after_zero->second, its_size);
    std::vector<std::uint8_t> no_irap = configuration;
    append(no_irap, trailing);
    EXPECT_FALSE(find_inserted_configuration(no_irap, "hevc", configuration.size(), adler32(configuration)));
    std::vector<std::uint8_t> after_a_slice = trailing;
    append(after_a_slice, configuration);
    append(after_a_slice, cra);
    EXPECT_FALSE(find_inserted_configuration(after_a_slice, "hevc", configuration.size(), adler32(configuration)));
}

// An HEVC packet in Annex B: each unit (type, layer) after a 00 00 01 start
// code, with its two header bytes and a byte of payload.
std::vector<std::uint8_t> hevc_packet(const std::vector<std::pair<int, int>>& units) {
    std::vector<std::uint8_t> packet;
    for (const auto& [type, layer] : units) {
        packet.insert(packet.end(), {0, 0, 1, static_cast<std::uint8_t>((type << 1) | (layer >> 5)),
                                     static_cast<std::uint8_t>(((layer & 31) << 3) | 1), 0x80});
    }
    return packet;
}

constexpr int vps = 32, sps = 33, pps = 34, sei = 39, trail_r = 1, radl_n = 6, rasl_n = 8, rasl_r = 9, bla_w_lp = 16,
              idr_w_radl = 19, cra = 21;

// A stream copy cut at a CRA starts with the CRA's RASL pictures, which
// FFmpeg's decoding drops: they are passed over, up to the first picture
// that is neither RASL nor RADL, and only HEVC's.
TEST(GpuFrames, PassesOverTheRaslPicturesOfTheCraAVideoStartsWith) {
    using Verdict = LeadingPictures::Verdict;
    LeadingPictures cut("hevc");
    EXPECT_EQ(cut.take(hevc_packet({{vps, 0}, {sps, 0}, {pps, 0}, {sei, 0}, {cra, 0}})), Verdict::feed);
    EXPECT_EQ(cut.take(hevc_packet({{sei, 0}})), Verdict::feed);  // no picture: decides nothing
    EXPECT_EQ(cut.take(hevc_packet({{rasl_r, 0}})), Verdict::skip);
    EXPECT_EQ(cut.take(hevc_packet({{radl_n, 0}})), Verdict::feed);
    // A 4-byte start code (00 00 00 01) is a 00 00 01 one after a zero.
    std::vector<std::uint8_t> long_start = hevc_packet({{rasl_n, 0}});
    long_start.insert(long_start.begin(), 0);
    EXPECT_EQ(cut.take(long_start), Verdict::skip);
    // An enhancement layer's slice first: the base layer's picture decides.
    EXPECT_EQ(cut.take(hevc_packet({{rasl_n, 1}, {trail_r, 0}})), Verdict::feed);
    EXPECT_EQ(cut.take(hevc_packet({{rasl_n, 0}})), Verdict::feed);  // a later RASL picture is decoded
    EXPECT_EQ(cut.skipped(), 2);

    LeadingPictures bla("hevc");
    EXPECT_EQ(bla.take(hevc_packet({{bla_w_lp, 0}})), Verdict::feed);
    EXPECT_EQ(bla.take(hevc_packet({{rasl_n, 0}})), Verdict::skip);
    // One with parameter sets, which FFmpeg's decoder would read, is refused.
    EXPECT_EQ(bla.take(hevc_packet({{pps, 0}, {rasl_n, 0}})), Verdict::refuse);

    LeadingPictures idr("hevc");  // an IDR picture has no RASL pictures
    EXPECT_EQ(idr.take(hevc_packet({{idr_w_radl, 0}})), Verdict::feed);
    EXPECT_EQ(idr.take(hevc_packet({{rasl_n, 0}})), Verdict::feed);

    LeadingPictures h264("h264");  // other codecs' units are not HEVC's
    EXPECT_EQ(h264.take(hevc_packet({{cra, 0}})), Verdict::feed);
    EXPECT_EQ(h264.take(hevc_packet({{rasl_n, 0}})), Verdict::feed);
    EXPECT_EQ(h264.skipped(), 0);
}

// A VVC packet in Annex B: each unit (type, layer) after a 00 00 01 start
// code, with its two header bytes (layer first, then type) and a payload byte.
std::vector<std::uint8_t> vvc_packet(const std::vector<std::pair<int, int>>& units) {
    std::vector<std::uint8_t> packet;
    for (const auto& [type, layer] : units) {
        packet.insert(packet.end(), {0, 0, 1, static_cast<std::uint8_t>(layer & 0x3f),
                                     static_cast<std::uint8_t>((type << 3) | 1), 0x80});
    }
    return packet;
}

// A VVC stream started at a CRA picture (a seek into an open-GOP encode) has
// its RASL pictures given to VVdeC, which drops them as FFmpeg's decoding does,
// but may read their parameter sets: hidden, not passed over. One started at a
// GDR picture is refused; an IDR picture has no RASL pictures.
TEST(GpuFrames, HidesTheRaslPicturesOfTheCraAVvcStreamStartsWith) {
    using Verdict = LeadingPictures::Verdict;
    constexpr int vvc_sps = 15, vvc_aps = 17, vvc_sei = 23, vvc_radl = 2, vvc_rasl = 3, vvc_trail = 0, vvc_idr = 7,
                  vvc_cra = 9, vvc_gdr = 10;
    LeadingPictures seek("vvc");
    EXPECT_EQ(seek.take(vvc_packet({{vvc_sps, 0}, {vvc_sei, 0}, {vvc_cra, 0}})), Verdict::feed);
    EXPECT_EQ(seek.take(vvc_packet({{vvc_aps, 0}, {vvc_rasl, 0}})), Verdict::hide);  // its APS read by VVdeC
    EXPECT_EQ(seek.take(vvc_packet({{vvc_radl, 0}})), Verdict::feed);
    EXPECT_EQ(seek.take(vvc_packet({{vvc_rasl, 0}})), Verdict::hide);
    EXPECT_EQ(seek.take(vvc_packet({{vvc_trail, 0}})), Verdict::feed);
    EXPECT_EQ(seek.take(vvc_packet({{vvc_rasl, 0}})), Verdict::feed);  // a later RASL picture is shown
    EXPECT_EQ(seek.skipped(), 2);
    LeadingPictures enhancement("vvc");  // the base layer's slice decides
    EXPECT_EQ(enhancement.take(vvc_packet({{vvc_cra, 0}})), Verdict::feed);
    EXPECT_EQ(enhancement.take(vvc_packet({{vvc_rasl, 1}, {vvc_trail, 0}})), Verdict::feed);
    LeadingPictures from_idr("vvc");
    EXPECT_EQ(from_idr.take(vvc_packet({{vvc_idr, 0}})), Verdict::feed);
    EXPECT_EQ(from_idr.take(vvc_packet({{vvc_rasl, 0}})), Verdict::feed);
    LeadingPictures from_gdr("vvc");
    EXPECT_EQ(from_gdr.take(vvc_packet({{vvc_gdr, 0}})), Verdict::refuse);
}

// FFmpeg's warnings that it changed timestamps as it copied the packets, but
// not framecrc's note of a packet without any, which the reader handles.
TEST(GpuFrames, TellsFfmpegsTimestampWarningsFromItsNoteOfNone) {
    EXPECT_TRUE(warns_of_changed_timestamps(
        "[out#1/framecrc @ 000001] Non-monotonic DTS; previous: 245, current: 0; changing to 246."));
    EXPECT_TRUE(warns_of_changed_timestamps("Invalid timestamps stream=0, pts=7, dts=9"));
    EXPECT_FALSE(warns_of_changed_timestamps(
        "[framecrc @ 000001] Timestamps are unset in a packet for stream 0. This is deprecated and will stop "
        "working in the future. Fix your code to set the timestamps properly"));
    EXPECT_FALSE(warns_of_changed_timestamps("Stream #0:0: Video: hevc (Main 10), yuv420p10le"));
    // The MP4 reader's edit-list notes (a VVenC MP4's), not a rewrite
    EXPECT_FALSE(warns_of_changed_timestamps(
        "[in#0 @ 000001] st: 0 edit list: 1 Missing key frame while searching for timestamp: 2560"));
    EXPECT_FALSE(warns_of_changed_timestamps(
        "[in#0 @ 000001] st: 0 edit list 1 Cannot find an index entry before timestamp: 2560."));
}

// Each video by its GPU's decoder or the software decoder (decoding.json). With the software decoder not bundled (or
// VML_SOFTWARE_DECODE set to ffmpeg) everywhere, and bundled where it is.
TEST(GpuFrames, DecodesTheVideosThePythonAppDecodesItself) {
    const Json reference = test::load_reference("decoding.json");
    int checked = 0;
    for (const Json& item : reference["decoders"]) {
        const SoftwareDecode software(item["software_decode"].get<std::string>());
        if (software_decoder_bundled() != item["bundled"].get<bool>()) {
            continue;  // the software decoder is not bundled for this system
        }
        if (item["source"] == "vulkan" || item["test"] == "vulkan") {
            continue;  // no plan had it then; now ProRes's alone has (VulkansProResGoesWithAnyMakersDecoder)
        }
        const auto accel = [](const Json& value) {
            return value.is_null() ? std::nullopt : std::optional(value.get<std::string>());
        };
        const HardwareDecoding decoding{accel(item["source"]), accel(item["test"])};
        SCOPED_TRACE(decoding.describe() + ", " + item["software_decode"].get<std::string>());
        const std::optional<std::pair<std::string, std::string>> decoders = decoders_here(decoding);
        if (item["decoders"].is_null()) {
            EXPECT_FALSE(decoders.has_value());
        } else {
            ASSERT_TRUE(decoders.has_value());
            EXPECT_EQ((std::vector<std::string>{decoders->first, decoders->second}),
                      item["decoders"].get<std::vector<std::string>>());
        }
        ++checked;
    }
    EXPECT_GE(checked, 16);  // at least the cases without the software decoder, but for Vulkan's
}

// The app decodes a pair itself (app_decoders) where it has decoders for it, but not one with a video whose size
// changes, nor one its decoders were found not to take.
TEST(GpuFrames, FfmpegDecodesAPairWhoseSizeChangesOrThatTheAppsDecodersRefused) {
    const test::DecodingTrusted trusted;
    const HardwareDecoding decoding{"cuda", "cuda"};
    VideoInfo source;
    source.path = "app-decoders-source.mkv";
    VideoInfo test;
    test.path = "app-decoders-test.mkv";
    const auto decoders = decoders_here(decoding);
    ASSERT_TRUE(decoders.has_value());
    EXPECT_EQ(app_decoders(source, test, decoding), decoders);
    VideoInfo scaled = test;
    scaled.scaled_to = std::pair(1920, 1080);
    EXPECT_FALSE(app_decoders(source, scaled, decoding).has_value());
    EXPECT_FALSE(app_decoders(scaled, test, decoding).has_value());
    note_app_decoding_refused(source.path, test.path);
    EXPECT_FALSE(app_decoders(source, test, decoding).has_value());
}

// A Mac's VideoToolbox pictures come to the app through its own decoder
// (VideoToolbox's engine in the software decoder's library), not FFmpeg's
// pipes; beside the software decoder too, for a video it decodes on the CPU.
// Only H.264, HEVC, VP9 and AV1: the rest stay with FFmpeg.
TEST(GpuFrames, VideoToolboxPicturesComeThroughTheAppsAppleDecoder) {
    EXPECT_EQ(decoder_here("videotoolbox"), std::optional<std::string>(std::string(apple_decoder)));
    EXPECT_EQ(decoders_here(HardwareDecoding{"videotoolbox", "videotoolbox"}),
              std::optional(std::pair<std::string, std::string>(apple_decoder, apple_decoder)));
    if (software_decoder_bundled()) {
        EXPECT_EQ(decoders_here(HardwareDecoding{"videotoolbox", std::nullopt}),
                  std::optional(std::pair<std::string, std::string>(apple_decoder, software_decoder)));
    }
    for (const std::string_view codec : {"h264", "hevc", "vp9", "av1"}) {
        EXPECT_TRUE(decodes_codec(codec, apple_decoder)) << codec;
    }
    for (const std::string_view codec : {"vvc", "mpeg2video", "ffv1", "dnxhd"}) {
        EXPECT_FALSE(decodes_codec(codec, apple_decoder)) << codec;
    }
}

TEST(GpuFrames, DnxUsesTheSoftwareDecoderForProgressiveYuv) {
    VideoInfo info;
    info.path = "clip.mxf";
    info.format_name = "mxf";
    info.codec_name = "dnxhd";
    info.width = 1920;
    info.height = 1080;
    info.pix_fmt = "yuv422p10le";
    info.field_order = "unknown";
    EXPECT_TRUE(decodes_codec(info.codec_name, software_decoder));
    EXPECT_EQ(plan_decode(info, std::nullopt).codec, "dnxhd");
    info.field_order = "tt";
    EXPECT_THROW(plan_decode(info, std::nullopt), GpuDecodeUnavailableError);
    info.field_order = "progressive";
    info.pix_fmt = "gbrp10le";
    EXPECT_THROW(plan_decode(info, std::nullopt), GpuDecodeUnavailableError);
    info.pix_fmt = "yuv444p12le";
    EXPECT_THROW(plan_decode(info, std::nullopt), GpuDecodeUnavailableError);
}

// ProRes on FFmpeg's Vulkan decoder, beside any maker's decoder of the other video.
TEST(GpuFrames, VulkansProResGoesWithAnyMakersDecoder) {
    for (const auto& [hwaccel, decoder] : {std::pair{"cuda", nvidia_decoder}, std::pair{"qsv", intel_decoder}}) {
        EXPECT_EQ(decoders_here(HardwareDecoding{"vulkan", hwaccel}),
                  std::optional(std::pair<std::string, std::string>(vulkan_decoder, decoder)));
    }
    EXPECT_EQ(decoders_here(HardwareDecoding{"cuda", "qsv"}), std::nullopt);  // two makers'
    EXPECT_TRUE(decodes_codec("prores", vulkan_decoder));
    EXPECT_FALSE(decodes_codec("hevc", vulkan_decoder));
}

// Every maker's decoder (a row with a -hwaccel) has each Capability or names
// it in exactly one gap, with its reason: an ability given to one maker fails
// here until every other maker's row says why it lacks it.
TEST(GpuDecoders, EveryMakerSaysWhyItLacksWhatItLacks) {
    int makers = 0;
    for (const GpuDecoder& row : gpu_decoders()) {
        if (row.hwaccel.empty()) {
            EXPECT_TRUE(row.gaps.empty()) << row.name;  // the app's own decoders are no maker's
            continue;
        }
        ++makers;
        for (const Capability capability : all_capabilities) {
            const auto named =
                std::ranges::count_if(row.gaps, [capability](const Gap& gap) { return gap.capability == capability; });
            EXPECT_EQ(named, has_capability(row, capability) ? 0 : 1)
                << row.name << ", capability " << static_cast<int>(capability);
        }
        for (const Gap& gap : row.gaps) {
            EXPECT_FALSE(gap.why.empty()) << row.name;
        }
    }
    EXPECT_EQ(makers, 5);  // NVIDIA, Intel, AMD, Apple, and FFmpeg's Vulkan decoder for any
}

// A video scored with H.274's film grain, which only the software decoder
// adds as it should, is decoded by it alone, which then also decodes it as
// a raw stream: FFmpeg could not decode it instead. Every VVC video's raw
// stream is decoded by VVdeC too.
TEST(GpuFrames, OnlyTheSoftwareDecoderAddsH274GrainAndThenDecodesRawStreams) {
    VideoInfo info;
    info.path = "encode.266";
    info.format_name = "vvc";
    info.codec_name = "vvc";
    info.pix_fmt = "yuv420p10le";
    info.width = 1920;
    info.height = 1080;
    info.film_grain = film_grain_h274;
    const DecodePlan raw = plan_decode(info, std::nullopt);
    EXPECT_TRUE(raw.software_only);
    EXPECT_TRUE(raw.untimed);
    EXPECT_EQ(raw.film_grain, 1);
    info.with_film_grain = false;  // VVdeC decodes the raw stream still, the grain left out
    const DecodePlan raw_without = plan_decode(info, std::nullopt);
    EXPECT_FALSE(raw_without.software_only);
    EXPECT_TRUE(raw_without.untimed);
    EXPECT_EQ(raw_without.film_grain, 0);
    info.format_name = "matroska,webm";
    const DecodePlan without = plan_decode(info, std::nullopt, 0, false, std::pair(1280, 720));
    EXPECT_FALSE(without.software_only || without.untimed);
    // Other elementary streams need a known display rate.
    VideoInfo hevc = info;
    hevc.codec_name = "hevc";
    hevc.film_grain.reset();
    hevc.with_film_grain.reset();
    hevc.path = "encode.hevc";
    hevc.format_name = "hevc";
    EXPECT_THROW(plan_decode(hevc, std::nullopt), GpuDecodeUnavailableError);
    hevc.timed_raw = true;
    hevc.fps = 24000.0 / 1001;
    EXPECT_TRUE(plan_decode(hevc, std::nullopt).untimed);
    hevc.field_order = "tt";
    EXPECT_THROW(plan_decode(hevc, std::nullopt), GpuDecodeUnavailableError);
    hevc.codec_name = "h264";
    hevc.format_name = "h264";
    hevc.pix_fmt = "yuv420p";
    EXPECT_TRUE(plan_decode(hevc, std::nullopt).untimed);
}

TEST(GpuFrames, TwelveBitInputsRequireAnEligibleCodecAndLayout) {
    VideoInfo info;
    info.width = 1920;
    info.height = 1080;
    info.profile = "4444";
    for (const char* codec : {"dnxhd", "hevc"}) {
        info.codec_name = codec;
        info.pix_fmt = "yuv444p12le";
        EXPECT_EQ(plan_decode(info, std::nullopt, 4, true).bit_depth, 12) << codec;
        info.pix_fmt = "yuva444p12le";
        EXPECT_THROW(plan_decode(info, std::nullopt, 4, true), GpuDecodeUnavailableError) << codec;
    }
    info.codec_name = "h264";
    info.pix_fmt = "yuv444p12le";
    EXPECT_THROW(plan_decode(info, std::nullopt, 4, true), GpuDecodeUnavailableError);
}

// ProRes's 10-bit 4:2:2 is decoded here, by the software decoder or Apple's: handed back 4:2:0, or as it is for Vship. Its
// 12-bit 4:4:4 needs a matching output mode. Odd 4:2:2 crops still need FFmpeg.
TEST(GpuFrames, ProResIsDecodedHere) {
    VideoInfo info;
    info.path = "film.mov";
    info.format_name = "mov,mp4,m4a,3gp,3g2,mj2";
    info.codec_name = "prores";
    info.profile = "HQ";
    info.pix_fmt = "yuv422p10le";
    info.width = 1920;
    info.height = 1080;
    constexpr std::size_t luma = 1920 * 1080 * 2;
    const DecodePlan plan = plan_decode(info, std::nullopt, 6);
    EXPECT_EQ(plan.frame_bytes(), luma * 3 / 2);
    EXPECT_TRUE(plan.makes_chroma());
    const DecodePlan kept = plan_decode(info, std::nullopt, 6, false, std::nullopt, "bicubic", true);
    EXPECT_EQ(kept.frame_bytes(), luma * 2);
    EXPECT_FALSE(kept.makes_chroma());
    EXPECT_FALSE(plan_decode(info, std::nullopt, 6, true).makes_chroma());
    EXPECT_TRUE(decodes_codec("prores", software_decoder));
    EXPECT_TRUE(decodes_codec("prores", apple_decoder));
    EXPECT_FALSE(decodes_codec("prores", nvidia_decoder));
    EXPECT_THROW(plan_decode(info, CropBox{0, 141, 1920, 798}), GpuDecodeUnavailableError);
    info.pix_fmt = "yuv444p12le";
    EXPECT_THROW(plan_decode(info, std::nullopt), GpuDecodeUnavailableError);
    EXPECT_THROW(plan_decode(info, std::nullopt, 4), GpuDecodeUnavailableError);
    info.profile = "4444";
    EXPECT_THROW(plan_decode(info, std::nullopt, 6), GpuDecodeUnavailableError);
    info.field_order = "tt";
    EXPECT_THROW(plan_decode(info, std::nullopt, 4), GpuDecodeUnavailableError);
    info.field_order.clear();
    const DecodePlan twelve = plan_decode(info, std::nullopt, 4, true);
    EXPECT_EQ(twelve.bit_depth, 12);
    EXPECT_EQ(twelve.frame_bytes(), luma);
    EXPECT_FALSE(twelve.makes_chroma());
    EXPECT_EQ(plan_decode(info, std::nullopt, 4, true, std::pair(1280, 720)).frame_bytes(), 1280u * 720 * 2);
    EXPECT_EQ(plan_decode(info, std::nullopt, 4, false).frame_bytes(), luma * 3 / 2);
    EXPECT_THROW(plan_decode(info, std::nullopt, 4, false, std::pair(1280, 720), "bicubic", true),
                 GpuDecodeUnavailableError);
    info.color_range = "pc";
    EXPECT_THROW(plan_decode(info, std::nullopt, 4, false), GpuDecodeUnavailableError);
    info.color_range.clear();
    info.profile = "XQ";
    const DecodePlan full = plan_decode(info, std::nullopt, 4, false, std::nullopt, "bicubic", true);
    EXPECT_EQ(full.frame_bytes(), luma * 3);
    EXPECT_FALSE(full.makes_chroma());
    info.pix_fmt = "yuva444p12le";
    EXPECT_EQ(plan_decode(info, std::nullopt, 4, true).frame_bytes(), luma);
    info.profile = "HQ";
    info.pix_fmt = "yuv422p10le";
    const auto partner = plan_decode(info, std::nullopt, 4, true);
    EXPECT_EQ(partner.shift, 4);
    EXPECT_FALSE(partner.makes_chroma());
    EXPECT_THROW(plan_decode(info, std::nullopt, 4, false), GpuDecodeUnavailableError);
}

// Every codec's 4:2:2 and 4:4:4 at 8 and 10 bits is decoded here, on the CPU or where a GPU takes it; not RGB in
// 4:4:4's planes, nor a crop that cuts an odd column of 4:4:4. Full-range 8-bit video compared at 10 bits is
// widened as FFmpeg widens its chroma layout.
TEST(GpuFrames, OtherChromaLayoutsAreDecodedHere) {
    VideoInfo info;
    info.path = "film.mkv";
    info.format_name = "matroska,webm";
    info.width = 1920;
    info.height = 1080;
    info.color_range = "pc";
    constexpr std::size_t luma = 1920 * 1080;
    for (const char* codec : {"h264", "hevc", "av1", "vp9", "mpeg2video", "ffv1", "dnxhd"}) {
        info.codec_name = codec;
        info.pix_fmt = "yuv422p";
        EXPECT_EQ(plan_decode(info, std::nullopt).frame_bytes(), luma * 3 / 2);
        EXPECT_EQ(plan_decode(info, std::nullopt, 0, false, std::nullopt, "bicubic", true).frame_bytes(), luma * 2);
        info.pix_fmt = "yuv444p10le";
        EXPECT_EQ(plan_decode(info, std::nullopt, 6, false, std::nullopt, "bicubic", true).frame_bytes(), luma * 6);
    }
    info.codec_name = "hevc";
    EXPECT_FALSE(decoder_supports(0, plan_decode(info, std::nullopt, 6), amd_decoder).first);
    EXPECT_THROW(plan_decode(info, CropBox{101, 0, 1800, 1080}), GpuDecodeUnavailableError);
    for (const auto& [pix_fmt, widened] : {std::pair{"yuvj420p", widen_repeat}, std::pair{"yuvj422p", widen_shift},
                                           std::pair{"yuvj444p", widen_shift}}) {
        info.pix_fmt = pix_fmt;
        DecodePlan plan = plan_decode(info, std::nullopt, 6);
        widen_to(plan, info, 10);
        EXPECT_EQ(plan.widen, widened) << pix_fmt;
    }
    info.pix_fmt = "yuv444p";
    info.color_space = "gbr";
    EXPECT_THROW(plan_decode(info, std::nullopt), GpuDecodeUnavailableError);
}

// A resolution test's test video (VideoInfo::resample_via) is scaled in two
// steps, as its two scale filters do, by the decoders that scale in two steps
// (NVIDIA's, Apple's and the software one), not by Intel's; a step that
// swscale would make in two of its own is left to FFmpeg.
TEST(GpuFrames, ScalesAResolutionTestInTwoStepsWhereTheDecoderDoes) {
    VideoInfo info;
    info.path = "film.mkv";
    info.format_name = "matroska,webm";
    info.codec_name = "hevc";
    info.pix_fmt = "yuv420p10le";
    info.width = 3840;
    info.height = 2160;
    info.resample_via = std::pair(1920, 1080);
    const DecodePlan plan = plan_decode(info, std::nullopt, 6, true, std::pair(3840, 2160));
    EXPECT_EQ(std::pair(plan.via_w, plan.via_h), std::pair(1920, 1080));
    EXPECT_TRUE(plan.scaled());  // back at its own size, but scaled on the way
    EXPECT_EQ(decoder_supports(0, plan, "intel").second, "this decoder does not scale in two steps; FFmpeg scales it");
    info.resample_via = std::pair(32, 18);  // 1/120: a bicubic filter of over 256 taps
    EXPECT_EQ(scaling_refusal(plan_decode(info, std::nullopt, 6, true, std::pair(3840, 2160)), "ffmpeg"),
              "so large a downscale is left to FFmpeg, which makes it in two steps");
}

// The decoder's pictures must match the packets fed: in timestamp order,
// each the next packet's, and one for every packet by the end. Those an MP4
// edit list cuts off are dropped.
TEST(GpuFrames, PicturesThatDoNotMatchThePacketsFailTheRun) {
    PictureChecks checks("the GPU's decoder");
    for (const long long pts : {0, 3000, 1000, 2000}) {  // in decode order
        checks.fed(pts, pts == 0);
    }
    EXPECT_TRUE(checks.take(0));  // discarded
    EXPECT_FALSE(checks.take(1000));
    EXPECT_FALSE(checks.take(2000));
    const auto message = [](const auto& call) {
        try {
            call();
        } catch (const GpuDecodeFailedError& error) {
            // The reason is for people; the kind is what the app goes by
            EXPECT_EQ(error.kind() == DecodeFailure::timestamps_repeat,
                      std::string_view(error.what()).find("packets repeat timestamps") != std::string_view::npos);
            return std::string(error.what());
        }
        return std::string();
    };
    EXPECT_EQ(message([&] { checks.check_end(); }), "the GPU's decoder gave 3 pictures for 4 packets");
    checks.take(3000);
    EXPECT_EQ(message([&] { checks.check_end(); }), "");
    EXPECT_EQ(message([&] { checks.take(2500); }), "the GPU's decoder gave pictures out of order");

    PictureChecks skipped("the software decoder");
    for (const long long pts : {0, 1000, 2000}) {
        skipped.fed(pts, false);
    }
    skipped.take(0);
    EXPECT_EQ(message([&] { skipped.take(2000); }), "the software decoder gave 1 pictures for 2 packets");
    PictureChecks made_up("the GPU's decoder");
    made_up.fed(1000, false);
    EXPECT_EQ(message([&] { made_up.take(500); }), "the GPU's decoder gave pictures the packets do not have");

    // A damaged file's packets that repeat a timestamp (a stream copy's: a
    // keyframe at 626, its next pictures all at 627) fail with the reason,
    // whichever picture comes out first.
    const std::string reason =
        ": the video's packets repeat timestamps, so its pictures cannot be matched to "
        "them. Its file's timestamps are broken, as a stream copy can leave them: cut it "
        "again from the original";
    PictureChecks repeated("the software decoder");
    for (const long long pts : {626, 627, 627, 627, 1960}) {
        repeated.fed(pts, false);
    }
    EXPECT_EQ(message([&] { repeated.take(1960); }), "the software decoder gave 0 pictures for 1 packets" + reason);
    PictureChecks twice("the software decoder");
    for (const long long pts : {626, 627, 627}) {
        twice.fed(pts, false);
    }
    twice.take(626);
    twice.take(627);
    EXPECT_EQ(message([&] { twice.take(627); }), "the software decoder gave pictures out of order" + reason);
    EXPECT_EQ(message([&] { twice.check_end(); }), "the software decoder gave 2 pictures for 3 packets" + reason);
    // A failure before the repeat is reached is the decoder's, as before.
    PictureChecks later("the software decoder");
    for (const long long pts : {0, 1000, 2000, 3000, 3000}) {
        later.fed(pts, false);
    }
    later.take(0);
    EXPECT_EQ(message([&] { later.take(2000); }), "the software decoder gave 1 pictures for 2 packets");
}

// A pass's own process takes its parent's answer to whether a video repeats timestamps (the request's
// timestamps_repeat): it doesn't run ffprobe again for it, once a pass, for every pair.
TEST(GpuFrames, AnAnswerGivenByTheParentProcessIsNotAskedAgain) {
    const std::filesystem::path file = "given-by-the-parent.mkv";  // no such file: asking ffprobe would fail
    EXPECT_FALSE(timestamps_repeat_known(file).has_value());
    note_timestamps_repeat(file, true);
    EXPECT_TRUE(timestamps_repeat_early("no-such-ffprobe", file));
    EXPECT_EQ(timestamps_repeat_known(file), std::optional<bool>(true));
    VideoInfo container;
    container.path = file;
    VideoInfo raw;
    raw.path = "untimed.hevc";
    raw.format_name = "hevc";
    raw.timed_raw = true;
    note_timestamps_repeat(raw.path, true);  // Irrelevant to the synthetic clock.
    EXPECT_FALSE(packets_repeat_timestamps("no-such-ffprobe", raw, raw));
    EXPECT_TRUE(packets_repeat_timestamps("no-such-ffprobe", raw, container));
    EXPECT_TRUE(packets_repeat_timestamps("no-such-ffprobe", container, raw));
}

// A test video encoded again under the same name, as an encoder overwrites its output, is no longer given the
// old file's answers: its packets are asked again and the app's decoders tried again. The same size here, so
// that only its time tells it apart; the other pair, untouched, keeps its answer.
TEST(GpuFrames, AVideoReplacedUnderTheSameNameIsAskedAgain) {
    const TempFolder folder = TempFolder::make<std::runtime_error>("decode_facts_test", "no temporary folder");
    const auto write = [](const std::filesystem::path& path, std::string_view bytes) {
        std::ofstream(path, std::ios::binary) << bytes;
    };
    const std::filesystem::path source = folder.path() / "source.mkv";
    const std::filesystem::path test = folder.path() / "test.mkv";
    const std::filesystem::path other = folder.path() / "other.mkv";
    write(source, "source");
    write(test, "test 1");
    write(other, "other");
    note_timestamps_repeat(test, true);
    note_app_decoding_refused(source, test);
    note_app_decoding_refused(source, other);
    const auto time = std::filesystem::last_write_time(test);
    write(test, "test 2");
    std::filesystem::last_write_time(test, time + std::chrono::hours(1));
    EXPECT_FALSE(timestamps_repeat_known(test).has_value());
    EXPECT_FALSE(app_decoding_refused(source, test));
    EXPECT_TRUE(app_decoding_refused(source, other));
}

TEST(GpuFrames, NalLengthSizeAndAnnexBConversion) {
    // avcC: version 1, lengthSizeMinusOne in byte 4.
    const std::vector<std::uint8_t> avcc4 = {1, 0x64, 0, 0x28, 0xFF, 0xE1, 0};
    const std::vector<std::uint8_t> avcc2 = {1, 0x64, 0, 0x28, 0xFD, 0xE1, 0};
    const std::vector<std::uint8_t> avcc3 = {1, 0x64, 0, 0x28, 0xFE, 0xE1, 0};
    EXPECT_EQ(nal_length_size("h264", avcc4), 4);
    EXPECT_EQ(nal_length_size("h264", avcc2), 2);
    EXPECT_EQ(nal_length_size("h264", avcc3), 0);  // 3-byte length forbidden by ISO 14496-15
    EXPECT_EQ(nal_length_size("h264", std::vector<std::uint8_t>{0, 0, 0, 1, 0x67}), 0);

    // hvcC: version 1, lengthSizeMinusOne in byte 21.
    std::vector<std::uint8_t> hvcc(23, 0);
    hvcc[0] = 1;
    hvcc[21] = 0xFF;
    EXPECT_EQ(nal_length_size("hevc", hvcc), 4);

    // vvcC: lengthSizeMinusOne in bits 2..1 of byte 0.
    const std::vector<std::uint8_t> vvcc = {0x07, 0, 0, 0, 0};
    EXPECT_EQ(nal_length_size("vvc", vvcc), 4);

    // 2-byte length-prefixed packet -> 4-byte Annex B start codes.
    const std::vector<std::uint8_t> pkt = {0x00, 0x02, 0x65, 0x88, 0x00, 0x01, 0x41};
    std::vector<std::uint8_t> out;
    EXPECT_TRUE(length_prefixed_to_annex_b(pkt, 2, out));
    EXPECT_EQ(out, (std::vector<std::uint8_t>{0, 0, 0, 1, 0x65, 0x88, 0, 0, 0, 1, 0x41}));

    // Truncated packet returns false.
    const std::vector<std::uint8_t> bad = {0x00, 0x05, 0x65, 0x88};
    out.clear();
    EXPECT_FALSE(length_prefixed_to_annex_b(bad, 2, out));
}

}  // namespace
}  // namespace vml
