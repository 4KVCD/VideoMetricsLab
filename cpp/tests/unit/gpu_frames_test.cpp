// Packet parsing, decode planning and picture checks, without opening a decoder.
#include "vml/gpu_frames.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bitstream.h"
#include "vvdec_host.h"
#include "framecrc_listing.h"
#include "isolated_parts.h"
#include "packet_reader.h"
#include "range_seek_parts.h"
#include "reference.h"
#include "test_data.h"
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
#include "vml/platform/paths.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using Bytes = std::vector<std::uint8_t>;

TEST(VvcPictures, CropsPaddedPlanesAndKeepsTheRequestedSampleAlignment) {
    struct Component {
        const unsigned char* ptr;
        unsigned width, height, stride, bytesPerSample;
    };
    struct Picture {
        unsigned numPlanes;
        Component planes[3];
    };
    std::uint16_t y[24]{}, u[6]{}, v[6]{};
    y[14] = 1000;
    y[15] = 1;
    y[20] = 2;
    y[21] = 3;
    u[4] = 500;
    v[4] = 501;
    auto bytes = [](auto* p) { return reinterpret_cast<unsigned char*>(p); };
    Picture picture{3, {{bytes(y), 4, 4, 12, 2}, {bytes(u), 2, 2, 6, 2}, {bytes(v), 2, 2, 6, 2}}};
    Params p{};
    p.width = p.height = 4;
    p.bit_depth = 10;
    p.crop_x = p.crop_y = p.crop_w = p.crop_h = 2;
    p.shift = 6;
    VvcRows rows[3]{};
    ASSERT_TRUE(vvc_rows(picture, p, rows));
    EXPECT_EQ(rows[0].data, bytes(y + 14));
    EXPECT_EQ(rows[0].stride, 12u);
    EXPECT_EQ(rows[1].data, bytes(u + 4));
    EXPECT_EQ(rows[2].data, bytes(v + 4));
    std::vector<std::uint16_t> out(6);
    ASSERT_TRUE(copy_vvc_picture(picture, p, bytes(out.data())));
    EXPECT_EQ(out, (std::vector<std::uint16_t>{1000, 1, 2, 3, 500, 501}));
    picture.numPlanes = 1;
    EXPECT_FALSE(copy_vvc_picture(picture, p, bytes(out.data())));
    p.luma_only = 1;
    p.shift = 0;
    ASSERT_TRUE(copy_vvc_picture(picture, p, bytes(out.data())));
    EXPECT_EQ(out, (std::vector<std::uint16_t>{64000, 64, 128, 192, 500, 501}));
    picture.planes[0].stride = 6;
    EXPECT_FALSE(copy_vvc_picture(picture, p, bytes(out.data())));
}

TEST(Bitstream, AUnitIsReadOnlyWhereTwoBytesOfItAreLeft) {
    using namespace bitstream;
    struct Case {
        Bytes packet;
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
        SCOPED_TRACE(::testing::PrintToString(one.packet));
        std::vector<std::pair<std::size_t, int>> units;
        std::size_t size = 0;
        for_each_nal_unit(one.packet, NalCodec::vvc, [&](const NalUnit& unit) {
            units.emplace_back(unit.at, unit.type);
            size = unit_bytes(one.packet, unit).size();
            return true;
        });
        EXPECT_EQ(units, one.units);
        EXPECT_EQ(size, one.last_size);
    }
    int seen = 0;
    for_each_nal_unit(cases[5].packet, NalCodec::vvc, [&](const NalUnit&) { return ++seen < 1; });
    EXPECT_EQ(seen, 1);  // no more once told to stop
}

TEST(GpuFrames, H264OpensCleanlyAtAnIdrOrAnExactRecoveryPoint) {
    // An SEI holding one recovery point (payload type 6, one byte of bits), then an I slice (type 7).
    const auto packet = [](std::uint8_t recovery_bits, std::uint8_t slice) {
        return Bytes{0, 0, 0, 1, 0x06, 0x06, 0x01, recovery_bits, 0x80,
                     0, 0, 0, 1, 0x41, slice, 0x80};
    };
    constexpr std::uint8_t i_slice = 0x88;  // first_mb_in_slice 0, slice_type 7 (I)
    constexpr std::uint8_t p_slice = 0x98;  // slice_type 5 (P)
    // Bits: recovery_frame_cnt (ue), exact_match_flag, broken_link_flag, changing_slice_group_idc (2).
    constexpr std::uint8_t exact = 0xC0;          // 1 1 0 00: 0 frames, exact, unbroken
    constexpr std::uint8_t approximate = 0x80;    // 1 0 0 00: not exact
    constexpr std::uint8_t one_frame = 0x50;      // 010 1 0 00: recovered a frame later
    constexpr std::uint8_t broken = 0xE0;         // 1 1 1 00: broken link
    const auto recovery = packet(exact, i_slice), p_picture = packet(exact, p_slice);
    EXPECT_EQ(keyframe_kind("h264", recovery), "recovery_point");
    EXPECT_TRUE(h264_exact_recovery_point(recovery));
    for (auto bits : {approximate, one_frame, broken}) {
        EXPECT_FALSE(h264_opens_cleanly(packet(bits, i_slice))) << static_cast<int>(bits);
    }
    EXPECT_FALSE(h264_opens_cleanly(p_picture));  // a recovery point on a P picture: not here
    const Bytes idr{0, 0, 0, 1, 0x65, 0x88, 0x80};
    EXPECT_TRUE(h264_opens_cleanly(idr));
    EXPECT_TRUE(frames_parts::accepts_landing("h264", idr, 30, 30));
    const Bytes bare_i{0, 0, 0, 1, 0x41, i_slice, 0x80};
    EXPECT_FALSE(h264_opens_cleanly(bare_i));  // an I picture with no recovery point
    EXPECT_TRUE(h264_i_picture(bare_i));
    EXPECT_TRUE(h264_i_picture(idr));
    EXPECT_FALSE(h264_i_picture(p_picture));

    EXPECT_EQ(keyframe_kind("h264", bare_i), "other");
    EXPECT_TRUE(h264_idr_picture(idr, 0));
    EXPECT_FALSE(h264_idr_picture(recovery, 0));
    EXPECT_TRUE(h264_idr_picture(Bytes{0, 0, 0, 2, 0x06, 0x80, 0, 0, 0, 2, 0x65, 0x88}, 4));
    EXPECT_TRUE(h264_idr_picture(Bytes{0, 2, 0x06, 0x80, 0, 2, 0x65, 0x88}, 2));
    EXPECT_FALSE(h264_idr_picture(Bytes{0, 0, 0, 2, 0x06, 0x80, 0, 0, 0, 2, 0x41, 0x88}, 4));
    EXPECT_FALSE(h264_idr_picture(Bytes{0, 0, 0, 9, 0x65, 0x88}, 4));  // cut short
    // What comes before the picture, where an SPS does.
    const Bytes with_sets{0, 0, 1, 0x67, 0x64, 0, 0, 1, 0x68, 0xEE, 0, 0, 1, 0x65, 0x88, 0x80};
    EXPECT_EQ(keyframe_kind("h264", with_sets), "idr");
    EXPECT_EQ(h264_sets_before_picture(with_sets).size(), 10u);
    EXPECT_TRUE(h264_sets_before_picture(idr).empty());
    // An SEI byte that needs emulation prevention (00 00 03) is read without it.
    // (another message first, of 3 bytes 00 00 01, written 00 00 03 01)
    const Bytes escaped{0, 0, 0, 1, 0x06, 0x05, 0x03, 0x00, 0x00, 0x03, 0x01, 0x06, 0x01,
                        exact, 0x80, 0, 0, 0, 1, 0x41, i_slice, 0x80};
    EXPECT_TRUE(h264_opens_cleanly(escaped));
    auto late = bare_i;
    append(late, recovery);
    EXPECT_FALSE(h264_exact_recovery_point(late));  // an SEI after the first slice belongs to a later picture
}

TEST(GpuFrames, ConfigurationRecordsAndLengthPrefixedPackets) {
    const Bytes avcc{1, 0x64, 0, 0x28, 0xFF, 0xE1, 0, 3, 0x67, 0x64, 0x28, 2, 0, 2, 0x68, 0xEE, 0, 1, 0x68};
    const Bytes expected{0, 0, 0, 1, 0x67, 0x64, 0x28, 0, 0, 0, 1, 0x68, 0xEE, 0, 0, 0, 1, 0x68};
    EXPECT_EQ(h264_parameter_sets(avcc), expected);
    EXPECT_EQ(h264_parameter_sets(expected), expected);
    EXPECT_TRUE(h264_parameter_sets({avcc.begin(), avcc.end() - 1}).empty());
    EXPECT_TRUE(h264_parameter_sets({}).empty());
    EXPECT_EQ(nal_length_size("h264", expected), 0);
    Bytes hvcc(23);
    hvcc[0] = 1;
    constexpr int lengths[]{1, 2, 0, 4};  // Three-byte lengths are forbidden.
    for (std::uint8_t code = 0; code < 4; ++code) {
        SCOPED_TRACE(static_cast<int>(code));
        const int length = lengths[code];
        auto record = avcc;
        record[4] = hvcc[21] = static_cast<std::uint8_t>(0xFC | code);
        EXPECT_EQ(nal_length_size("h264", record), length);
        EXPECT_EQ(nal_length_size("hevc", hvcc), length);
        EXPECT_EQ(nal_length_size("vvc", Bytes{static_cast<std::uint8_t>(2 * code + 1), 0, 0, 0, 0}), length);
    }
    for (const auto* codec : {"h264", "hevc", "vvc", "av1"}) {
        EXPECT_EQ(nal_length_size(codec, Bytes{1}), 0);
    }
    const Bytes packet{0, 2, 0x65, 0x88, 0, 1, 0x41};
    Bytes out;
    EXPECT_TRUE(length_prefixed_to_annex_b(packet, 2, out, 11));
    EXPECT_EQ(out, (Bytes{0, 0, 0, 1, 0x65, 0x88, 0, 0, 0, 1, 0x41}));
    out.clear();
    EXPECT_FALSE(length_prefixed_to_annex_b(packet, 2, out, 10));
    for (const auto& bad : {Bytes{0, 5, 0x65, 0x88}, Bytes{0}, Bytes{0, 0}}) {
        EXPECT_FALSE(length_prefixed_to_annex_b(bad, 2, out)) << ::testing::PrintToString(bad);
    }
    for (int length : {0, 3, 5}) {
        EXPECT_FALSE(length_prefixed_to_annex_b(packet, length, out)) << length;
    }
}

TEST(GpuFrames, FindsOnlyTheMatchingConfigurationBeforeAnIrap) {
    const Bytes sei{0, 0, 0, 1, 78, 1, 5}, cra{0, 0, 0, 1, 42, 1, 0xAF, 0x80}, trailing{0, 0, 0, 1, 2, 1, 0x80};
    const Bytes sets{0, 0, 0, 1, 64, 1, 7, 0, 0, 0, 1, 66, 1, 8, 0, 0, 0, 1, 68, 1, 9};
    const auto find = [](Bytes prefix, const Bytes& config, const Bytes& following, bool stale = false) {
        // framecrc uses Adler-32 starting from zero.
        std::uint32_t a = 0, b = 0;
        for (auto byte : config) {
            a += byte;
            b += a;
        }
        append(prefix, config);
        append(prefix, following);
        return find_inserted_configuration(prefix, "hevc", config.size(), ((b << 16) | a) + (stale ? 1u : 0u));
    };
    const auto inserted = find(sei, sets, cra);
    ASSERT_TRUE(inserted);
    EXPECT_EQ(inserted->first, sei.size());
    EXPECT_EQ(inserted->second, sei.size() + sets.size());
    EXPECT_FALSE(find(sei, sets, cra, true));
    EXPECT_FALSE(find({}, sets, trailing));
    EXPECT_FALSE(find(trailing, sets, cra));
    Bytes empty_unit{0, 0, 1};
    append(empty_unit, cra);
    EXPECT_EQ(find({}, sets, empty_unit).value().second, sets.size());
    Bytes zero = sets;
    zero.push_back(0);
    EXPECT_EQ(find({}, zero, cra).value().second, zero.size());
}

// HEVC stores the type in the first header byte, VVC in the second.
Bytes nal(int type, bool vvc, int layer = 0) {
    const int first = vvc ? layer : (type << 1) | (layer >> 5);
    const int second = vvc ? (type << 3) | 1 : ((layer & 31) << 3) | 1;
    return {0, 0, 1, static_cast<std::uint8_t>(first), static_cast<std::uint8_t>(second), 0x80};
}

TEST(GpuFrames, KeyframeKindComesFromTheFirstSlice) {
    using Kinds = std::initializer_list<std::pair<int, const char*>>;
    const Kinds hevc{{19, "idr"}, {20, "idr"}, {21, "cra"}, {16, "bla"}, {1, "other"}, {22, "other"}, {23, "other"}};
    for (const auto& [type, kind] : hevc) {
        Bytes packet{0, 0, 0, 1, 0x40, 1, 0x0C};
        append(packet, nal(type, false));
        EXPECT_EQ(keyframe_kind("hevc", packet), kind) << type;
    }
    const Kinds vvc{{7, "idr"}, {8, "idr"}, {9, "cra"}, {10, "gdr"}, {11, "other"}};
    for (const auto& [type, kind] : vvc) {
        EXPECT_EQ(keyframe_kind("vvc", nal(type, true)), kind) << type;
    }
    EXPECT_EQ(keyframe_kind("av1", {0x12, 0}), "keyframe");
}

TEST(GpuFrames, HevcSkipsLeadingRaslWhileVvcHidesItAndReadsItsParameterSets) {
    using enum LeadingPictures::Verdict;
    for (bool vvc : {false, true}) {
        const auto codec = vvc ? "vvc" : "hevc";
        SCOPED_TRACE(codec);
        const auto packet = [vvc](std::initializer_list<int> types) {
            Bytes bytes;
            for (int type : types) append(bytes, nal(type, vvc));
            return bytes;
        };
        const int cra = vvc ? 9 : 21, rasl = vvc ? 3 : 8, trail = vvc ? 0 : 1;
        LeadingPictures cut(codec);
        EXPECT_EQ(cut.take(vvc ? packet({15, 23, cra}) : packet({32, 33, 34, 39, cra})), feed);
        EXPECT_EQ(cut.take(packet({vvc ? 23 : 39})), feed);
        EXPECT_EQ(cut.take(vvc ? packet({17, rasl}) : packet({9})), vvc ? hide : skip);
        EXPECT_EQ(cut.take(packet({vvc ? 2 : 6})), feed);  // RADL
        auto long_start = packet({rasl});
        long_start.insert(long_start.begin(), 0);
        EXPECT_EQ(cut.take(long_start), vvc ? hide : skip);
        auto enhancement = nal(rasl, vvc, 1);
        append(enhancement, packet({trail}));  // Only the base layer decides.
        EXPECT_EQ(cut.take(enhancement), feed);
        EXPECT_EQ(cut.take(packet({rasl})), feed);
        EXPECT_EQ(cut.skipped(), 2);
        LeadingPictures idr(codec);
        EXPECT_EQ(idr.take(packet({vvc ? 7 : 19})), feed);
        EXPECT_EQ(idr.take(packet({rasl})), feed);
    }
    LeadingPictures bla("hevc"), gdr("vvc"), h264("h264");
    EXPECT_EQ(gdr.take(nal(10, true)), refuse);
    EXPECT_EQ(bla.take(nal(16, false)), feed);
    EXPECT_EQ(bla.take(nal(8, false)), skip);
    auto pps = nal(34, false);
    append(pps, nal(8, false));
    EXPECT_EQ(bla.take(pps), refuse);
    EXPECT_EQ(h264.take(nal(21, false)), feed);
    EXPECT_EQ(h264.take(nal(8, false)), feed);
    EXPECT_EQ(h264.skipped(), 0);
}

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
    using TimeBase = std::pair<std::string_view, std::string_view>;
    EXPECT_EQ(framecrc::time_base_of("#tb 0: 1/90000"), TimeBase("1", "90000"));
    EXPECT_FALSE(framecrc::time_base_of("#tb 1: 1/90000"));
    EXPECT_FALSE(framecrc::time_base_of("#sar 0: 1/1"));
}

TEST(GpuFrames, KeyframesAreSplitByTheirListedSizes) {
    const std::string listing = "#tb 0: 1/1000\n#media_type 0: video\n"
                                "0,        -83,          0,       42,        7, 0x1\n"
                                "0,       1960,       2002,       42,        7, 0x2\n";
    const Bytes data{0, 0, 0, 1, 0x65, 0x88, 0x80, 0, 0, 0, 1, 0x41, 0x88, 0x80};
    const std::string packets(reinterpret_cast<const char*>(data.data()), data.size());
    const auto found = keyframes_from_listing(listing, packets, "h264");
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
    const auto listed = keyframes_from_listing(mpeg2, "", "mpeg2video");
    ASSERT_TRUE(listed);
    ASSERT_EQ(listed->size(), 1u);
    EXPECT_EQ((*listed)[0].kind, "keyframe");
    EXPECT_EQ((*listed)[0].time, 0.04);
}

TEST(GpuFrames, RepeatedTimestampsRequireAGapToIndicateDamage) {
    EXPECT_TRUE(times_repeat_beside_a_gap({626, 627, 627, 627, 669, 711, 753, 1960}));
    EXPECT_TRUE(times_repeat_beside_a_gap({0, 80, 40, 80, 160, 200}));       // in decoding order
    EXPECT_FALSE(times_repeat_beside_a_gap({0, 0, 40, 40, 80, 80, 120}));    // two fields of each picture
    EXPECT_FALSE(times_repeat_beside_a_gap({0, 40, 200, 240, 280, 1000}));   // a variable frame rate
    EXPECT_FALSE(times_repeat_beside_a_gap({0, 0, 40}));                     // too few to say
    EXPECT_FALSE(times_repeat_beside_a_gap({}));
}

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

TEST(GpuFrames, LeadingPicturesAfterARecoveryPointMayBeDropped) {
    for (bool drop : {false, true}) {
        PictureChecks checks("decoder");
        for (int pts : {100, 60, 80, 140, 120}) checks.fed(pts, false, pts < 100);
        EXPECT_EQ(checks.earliest_waiting(), 60);
        for (int pts : {60, 80, 100, 120, 140}) {
            if (!drop || pts >= 100) {
                EXPECT_FALSE(checks.take(pts));
            }
        }
        EXPECT_FALSE(checks.earliest_waiting());
        EXPECT_NO_THROW(checks.check_end());
    }
    PictureChecks hidden("decoder");
    hidden.fed(60, false, true);
    EXPECT_NO_THROW(hidden.check_end());  // No later picture arrived to flush this optional packet.
}

TEST(GpuFrames, PicturesThatDoNotMatchThePacketsFailTheRun) {
    PictureChecks checks("the GPU's decoder");
    for (const long long pts : {0, 3000, 1000, 2000}) {  // in decode order
        checks.fed(pts, pts == 0);
    }
    EXPECT_TRUE(checks.take(0));  // discarded
    EXPECT_FALSE(checks.take(1000));
    EXPECT_FALSE(checks.take(2000));
    const auto failure = [](const auto& call, DecodeFailure expected = DecodeFailure::other) {
        try {
            call();
        } catch (const GpuDecodeFailedError& error) {
            EXPECT_EQ(error.kind(), expected);
            return std::string(error.what());
        }
        return std::string();  // Every failure below must supply a specific reason.
    };
    EXPECT_EQ(failure([&] { checks.check_end(); }), "the GPU's decoder gave 3 pictures for 4 packets");
    checks.take(3000);
    EXPECT_NO_THROW(checks.check_end());
    EXPECT_EQ(failure([&] { checks.take(2500); }), "the GPU's decoder gave pictures out of order");

    const auto mismatch = [&](std::initializer_list<int> fed, std::initializer_list<int> shown, int bad,
                              const std::string& why, DecodeFailure kind = DecodeFailure::other) {
        SCOPED_TRACE(::testing::PrintToString(fed));
        PictureChecks decoder("the software decoder");
        for (auto pts : fed) decoder.fed(pts, false);
        for (auto pts : shown) decoder.take(pts);
        const std::string reason = kind == DecodeFailure::timestamps_repeat
            ? ": the video's packets repeat timestamps, so its pictures cannot be matched to them. Its file's "
              "timestamps are broken, as a stream copy can leave them: cut it again from the original"
            : "";
        EXPECT_EQ(failure([&] { decoder.take(bad); }, kind), "the software decoder gave " + why + reason);
        if (kind == DecodeFailure::timestamps_repeat) {
            EXPECT_EQ(failure([&] { decoder.check_end(); }, kind), "the software decoder gave " +
                      std::to_string(shown.size()) + " pictures for " + std::to_string(fed.size()) + " packets" + reason);
        }
    };
    mismatch({1000}, {}, 500, "pictures the packets do not have");
    mismatch({100, 60}, {}, 100, "0 pictures for 1 packets");  // required leading picture
    mismatch({0, 1000, 2000}, {0}, 2000, "1 pictures for 2 packets");
    mismatch({626, 627, 627, 627, 1960}, {}, 1960, "0 pictures for 1 packets", DecodeFailure::timestamps_repeat);
    mismatch({626, 627, 627}, {626, 627}, 627, "pictures out of order", DecodeFailure::timestamps_repeat);
    mismatch({0, 1000, 2000, 3000, 3000}, {0}, 2000, "1 pictures for 2 packets");  // repeat is later
}

TEST(GpuFrames, PacketProbeRetriesAfterCancellationAndCachesFramecrcFallback) {
    const test::Folder folder;
    const auto file = folder.write("repeat.mkv", "fixture");
    const test::ScopedVariable packets("VML_TEST_PLAYBACK", "repeat-pts");
    EXPECT_FALSE(timestamps_repeat_early(VML_TEST_CHILD, file, [] { return true; }));
    EXPECT_FALSE(timestamps_repeat_known(file).has_value());
    EXPECT_TRUE(timestamps_repeat_early(VML_TEST_CHILD, file));
    EXPECT_EQ(timestamps_repeat_known(file), true);
}

TEST(GpuFrames, DecodeFactsSurviveOnlyForAnUnchangedFile) {
    const test::Folder folder;
    const auto source = folder.write("source.mkv", "source");
    const auto file = folder.write("test.mkv", "test 1");
    const auto other = folder.write("other.mkv", "other");
    const auto missing = platform::path_text(std::filesystem::absolute(folder / "ffmpeg.exe"));
    EXPECT_FALSE(timestamps_repeat_early(missing, file));
    EXPECT_FALSE(timestamps_repeat_known(file));  // A failed read must allow a later retry.
    Json request{{"source", {{"path", platform::path_text(source)}}},
                 {"distorted", {{"path", platform::path_text(file)}}},
                 {"timestamps_repeat", {{"source", false}, {"distorted", true}}}};
    isolated_parts::apply_parent_notes(request);
    EXPECT_EQ(timestamps_repeat_known(source), false);
    EXPECT_TRUE(timestamps_repeat_early(missing, file));
    const auto container = test::video(1920, 1080, file);
    auto raw = test::video(1920, 1080, folder / "untimed.hevc");
    raw.format_name = "hevc";
    raw.timed_raw = true;
    note_timestamps_repeat(raw.path, true);  // Irrelevant to the synthetic clock.
    EXPECT_FALSE(packets_repeat_timestamps(missing, raw, raw));
    EXPECT_TRUE(packets_repeat_timestamps(missing, raw, container));
    EXPECT_TRUE(packets_repeat_timestamps(missing, container, raw));

    const test::DecodingTrusted trusted;
    const HardwareDecoding decoding{"cuda", "cuda"};
    const auto original = test::video(1920, 1080, source);
    const auto decoders = decoders_here(decoding);
    ASSERT_TRUE(decoders);
    EXPECT_EQ(app_decoders(original, container, decoding), decoders);
    auto scaled = container;
    scaled.scaled_to = std::pair(1920, 1080);
    EXPECT_FALSE(app_decoders(original, scaled, decoding));
    EXPECT_FALSE(app_decoders(scaled, container, decoding));
    request["app_decoding_refused"] = true;
    isolated_parts::apply_parent_notes(request);
    EXPECT_FALSE(app_decoders(original, container, decoding));
    Json forwarded;
    add_pair_facts(forwarded, missing, original, container);
    EXPECT_EQ(forwarded.at("app_decoding_refused"), true);
    add_pair_facts(forwarded, missing, raw, container);
    EXPECT_EQ(forwarded.at("timestamps_repeat"), (Json{{"source", nullptr}, {"distorted", true}}));
    EXPECT_EQ(forwarded.at("app_decoding_refused"), false);  // Different source.
    note_app_decoding_refused(source, other);
    const auto time = std::filesystem::last_write_time(file);
    folder.write("test.mkv", "test 2");  // Same length, different timestamp.
    std::filesystem::last_write_time(file, time + std::chrono::hours(1));
    EXPECT_FALSE(timestamps_repeat_known(file));
    EXPECT_FALSE(app_decoding_refused(source, file));
    EXPECT_EQ(app_decoders(original, container, decoding), decoders);
    EXPECT_TRUE(app_decoding_refused(source, other));
}

VideoInfo clip(std::string codec, std::string format = "yuv420p10le") {
    auto video = test::video(1920, 1080, "video.mkv");
    video.format_name = "matroska,webm";
    video.codec_name = std::move(codec);
    video.pix_fmt = std::move(format);
    return video;
}

TEST(GpuFrames, DecodePlansPacketCommandsAndDecoderPairsMatchTheReference) {
    const auto reference = test::load_reference("decoding.json");
    test::check_rows(reference, "plans", 21, [&](const nlohmann::json& item) {
        auto info = clip(item.at("codec_name").get<std::string>(), item.at("pix_fmt").get<std::string>());
        info.width = item.at("width");
        info.height = item.at("height");
        std::optional<std::pair<int, int>> size;
        if (!item.at("size").is_null()) size = item.at("size").get<std::pair<int, int>>();
        try {
            const auto plan = plan_decode(info, test::crop_from(item.at("crop")), item.at("shift").get<int>(),
                                          item.at("luma_only").get<bool>(), size,
                                          item.at("algorithm").get<std::string>());
            ASSERT_FALSE(item.contains("error"));
            const Json actual{{"codec", plan.codec}, {"bit_depth", plan.bit_depth}, {"width", plan.width},
                              {"height", plan.height}, {"crop", {plan.crop_x, plan.crop_y, plan.crop_w, plan.crop_h}},
                              {"shift", plan.shift}, {"luma_only", plan.luma_only}, {"out", {plan.out_w, plan.out_h}},
                              {"scaler", plan.scaler}, {"scaled", plan.scaled()}, {"frame_bytes", plan.frame_bytes()}};
            EXPECT_EQ(actual, item.at("plan"));
        } catch (const GpuDecodeUnavailableError& error) {
            ASSERT_TRUE(item.contains("error")) << error.what();
            EXPECT_EQ(error.what(), item.at("error").get<std::string>());
        }
    });
    const auto& commands = reference.at("packet_commands").get_ref<const Json::object_t&>();
    ASSERT_EQ(commands.size(), 7u);
    for (const auto& [codec, expected] : commands) {
        auto command = packet_reader_command("<ffmpeg>", "video.mkv", codec, "<listing>");
        std::ranges::replace(command, input_path("video.mkv"), std::string("<video>"));
        EXPECT_EQ(Json(command), expected) << codec;
    }
    const test::ScopedVariable defaults(std::string(software_decode_variable), "");
    const bool bundled = software_decoder_bundled();
    int checked = 0;
    test::check_rows(reference, "decoders", 40, [&](const nlohmann::json& item) {
        const test::ScopedVariable software(std::string(software_decode_variable),
                                             item.at("software_decode").get<std::string>());
        if (software_decoder_bundled() != item.at("bundled").get<bool>()) return;
        if (item.at("source") == "vulkan" || item.at("test") == "vulkan") return;  // ProRes added later.
        const HardwareDecoding decoding{test::optional_text(item.at("source")), test::optional_text(item.at("test"))};
        const auto pair = decoders_here(decoding);
        EXPECT_EQ(pair ? Json(*pair) : Json(nullptr), item.at("decoders")) << decoding.describe();
        ++checked;
    });
    // The 16 forced FFmpeg pairs always apply. A bundled decoder also exercises the default pairs.
    EXPECT_EQ(checked, bundled ? 32 : 16);
}

TEST(GpuFrames, OnlyUnchangedPlanesCanBeLentOrHandedOver) {
    DecodePlan plan;
    plan.codec = "vvc";
    plan.bit_depth = 10;
    plan.width = plan.crop_w = 1919;
    plan.height = plan.crop_h = 1079;
    plan.shift = 6;
    EXPECT_EQ(PackedFrame(1919, 1079, 10).bytes(), plan.frame_bytes());
    for (const auto* backend : {"nvidia", "intel", "amd"}) {
        EXPECT_FALSE(can_lend_planes(plan, backend)) << backend;
    }
    EXPECT_TRUE(can_lend_planes(plan, software_decoder));
    plan.shift = 0;
    EXPECT_FALSE(can_lend_planes(plan, software_decoder));
    EXPECT_FALSE(can_lend_planes(plan, vvdec_decoder));
    plan = plan_decode(clip("vvc"), {}, 6);
    EXPECT_EQ(can_lend_planes(plan, vvdec_decoder), vvdec_host_pictures);
    EXPECT_TRUE(vvdec_takes(plan));
    auto enhanced = clip("vvc");
    enhanced.lcevc = true;
    EXPECT_FALSE(vvdec_takes(plan_decode(enhanced, {}, 6)));
    plan.codec = "hevc";
    EXPECT_FALSE(vvdec_takes(plan));
    plan.codec = "vvc";
    plan.film_grain = 1;
    plan.film_grain_kinds = film_grain_h274 | film_grain_h274_model_1;
    EXPECT_TRUE(vvdec_takes(plan));
    plan.film_grain_kinds = film_grain_afgs1;
    EXPECT_FALSE(vvdec_takes(plan));
    plan.film_grain = 0;
    EXPECT_TRUE(vvdec_takes(plan));
    auto scaled = plan;
    scaled.out_w = 1280;
    scaled.out_h = 720;
    EXPECT_FALSE(vvdec_takes(scaled));
    EXPECT_FALSE(can_lend_planes(scaled, software_decoder));
    plan.bit_depth = 8;
    plan.shift = 0;
    EXPECT_TRUE(can_lend_planes(plan, software_decoder));
    plan.widen = widen_shift;
    EXPECT_FALSE(can_lend_planes(plan, software_decoder));
    EXPECT_FALSE(vvdec_takes(plan));
    // The reference and any CPU companions require host pictures.
    const auto test = vvdec_use(true, false, false);
    const auto beside = vvdec_use(true, false, true);
    const auto source = vvdec_use(false, true, false);
    const auto pair = vvdec_use(true, true, false);
    EXPECT_TRUE(test.test && !test.reference && test.mixed);
    EXPECT_TRUE(beside.test && !beside.mixed);
    EXPECT_TRUE(source.reference && source.any() && !source.mixed);
    EXPECT_TRUE(pair.test && pair.reference && !pair.mixed);
    EXPECT_FALSE(vvdec_use(false, false, true).any());
}

TEST(GpuFrames, RaisingToTwelveBitsRequiresAHostCopy) {
    auto info = clip("hevc");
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

TEST(GpuFrames, AmdsDecodersDecodeOnTheAdapterD3d11vaDoes) {
    const auto previous = d3d11va_adapter_used();
    use_d3d11va_adapter(2);
    EXPECT_EQ(decoder_device(amd_decoder, 0), 2);
    EXPECT_EQ(decoder_device(media_foundation_decoder, 0), 2);
    const auto before = chosen_gpu();
    choose_gpu(std::nullopt);
    EXPECT_EQ(decoder_device(nvidia_decoder, 1), 0);
    choose_gpu(before);
    use_d3d11va_adapter(std::nullopt);
    EXPECT_EQ(decoder_device(amd_decoder, 0), -1);  // none named: the first AMD GPU
    use_d3d11va_adapter(previous);
}

TEST(GpuFrames, SupportedCodecAndDecoderCombinations) {
    using Pair = std::pair<std::string, std::string>;
    EXPECT_EQ(decoders_here({"videotoolbox", "videotoolbox"}), Pair(apple_decoder, apple_decoder));
    if (software_decoder_bundled()) {
        EXPECT_EQ(decoders_here({"videotoolbox", {}}), Pair(apple_decoder, software_decoder));
    }
    for (const auto* codec : {"h264", "hevc", "vp9", "av1", "prores"})
        EXPECT_TRUE(decodes_codec(codec, apple_decoder)) << codec;
    for (const auto* codec : {"vvc", "mpeg2video", "ffv1", "dnxhd"})
        EXPECT_FALSE(decodes_codec(codec, apple_decoder)) << codec;
    for (const auto& [hwaccel, decoder] : {std::pair{"cuda", nvidia_decoder}, std::pair{"qsv", intel_decoder}}) {
        EXPECT_EQ(decoders_here({"vulkan", hwaccel}), Pair(vulkan_decoder, decoder));
        EXPECT_EQ(decoders_here({hwaccel, "vulkan"}), Pair(decoder, vulkan_decoder));
    }
    EXPECT_TRUE(decodes_codec("prores", vulkan_decoder));
    EXPECT_FALSE(decodes_codec("hevc", vulkan_decoder));
    EXPECT_TRUE(decodes_codec("prores", software_decoder));
    EXPECT_TRUE(decodes_codec("dnxhd", software_decoder));
    for (const auto* codec : {"vc1", "wmv3"}) {
        EXPECT_TRUE(decodes_codec(codec, software_decoder));
        EXPECT_FALSE(decodes_codec(codec, apple_decoder));
        EXPECT_EQ(plan_decode(clip(codec, "yuv420p"), {}).codec, codec);
    }
}

TEST(GpuDecoders, EveryMakerSaysWhyItLacksWhatItLacks) {
    int makers = 0;
    for (const GpuDecoder& row : gpu_decoders()) {
        if (row.route.empty()) {
            EXPECT_TRUE(row.gaps.empty()) << row.name;  // the app's own decoders are no maker's
            continue;
        }
        ++makers;
        const auto check = [&](Capability capability, bool supported) {
            EXPECT_EQ(std::ranges::count(row.gaps, capability, &Gap::capability), supported ? 0 : 1)
                << row.name << ", capability " << static_cast<int>(capability);
        };
        check(Capability::decodes_in_app, !row.library.empty());
        check(Capability::hands_over, row.hand_over != HandOver::never);
        check(Capability::scales_in_two_steps, row.scales_in_two_steps);
        check(Capability::takes_other_chroma, row.takes_other_chroma);
        check(Capability::feeds_two_libraries, row.feeds_two_libraries);
        for (const Gap& gap : row.gaps) {
            EXPECT_FALSE(gap.why.empty()) << row.name;
        }
    }
    EXPECT_EQ(makers, 5);  // NVIDIA, Intel, AMD, Apple, and FFmpeg's Vulkan decoder for any
}

TEST(GpuFrames, RawStreamsNeedValidTimingAndACompatibleFieldOrder) {
    auto info = clip("vvc");
    info.path = "encode.266";
    info.format_name = "vvc";
    info.film_grain = film_grain_h274;
    const DecodePlan raw = plan_decode(info, {});
    EXPECT_TRUE(raw.software_only);
    EXPECT_TRUE(raw.untimed);
    EXPECT_EQ(raw.film_grain, 1);
    info.with_film_grain = false;  // VVdeC decodes the raw stream still, the grain left out
    const DecodePlan raw_without = plan_decode(info, {});
    EXPECT_FALSE(raw_without.software_only);
    EXPECT_TRUE(raw_without.untimed);
    EXPECT_EQ(raw_without.film_grain, 0);
    info.format_name = "matroska,webm";
    const DecodePlan without = plan_decode(info, {}, 0, false, std::pair(1280, 720));
    EXPECT_FALSE(without.software_only || without.untimed);
    info.vvc_palette = true;
    EXPECT_THROW(plan_decode(info, {}), GpuDecodeUnavailableError);
    auto hevc = clip("hevc");
    hevc.path = "encode.hevc";
    hevc.format_name = "hevc";
    EXPECT_THROW(plan_decode(hevc, {}), GpuDecodeUnavailableError);
    hevc.timed_raw = true;
    hevc.fps = 24000.0 / 1001;
    EXPECT_TRUE(plan_decode(hevc, {}).untimed);
    hevc.field_order = "tt";
    EXPECT_THROW(plan_decode(hevc, {}), GpuDecodeUnavailableError);
    hevc.codec_name = "h264";
    hevc.format_name = "h264";
    hevc.pix_fmt = "yuv420p";
    EXPECT_TRUE(plan_decode(hevc, {}).untimed);
}

TEST(GpuFrames, Vc1UsesDecodeTicksOnlyWithAKnownConstantAsfRate) {
    auto video = clip("vc1", "yuv420p");
    video.fps = video.nominal_fps = 25;
    video.format_name = "vc1";
    video.timed_raw = true;
    EXPECT_TRUE(plan_decode(video, {}).untimed);
    EXPECT_FALSE(video.can_use_vc1_decode_ticks());
    video.format_name = "asf";
    video.timed_raw = false;
    EXPECT_TRUE(video.can_use_vc1_decode_ticks());
    video.nominal_fps = 30;
    EXPECT_FALSE(video.can_use_vc1_decode_ticks());
    video.soft_pulldown = true;
    EXPECT_FALSE(video.can_use_vc1_decode_ticks());
}

TEST(GpuFrames, TwelveBitInputsRequireAnEligibleCodecAndLayout) {
    auto info = clip("dnxhd", "yuv422p10le");
    info.path = "clip.mxf";
    info.format_name = "mxf";
    info.field_order = "unknown";
    EXPECT_EQ(plan_decode(info, {}).codec, "dnxhd");
    info.field_order = "tt";
    EXPECT_THROW(plan_decode(info, {}), GpuDecodeUnavailableError);
    info.field_order = "progressive";
    info.pix_fmt = "gbrp10le";
    EXPECT_THROW(plan_decode(info, {}), GpuDecodeUnavailableError);
    info.pix_fmt = "yuv444p12le";
    EXPECT_THROW(plan_decode(info, {}), GpuDecodeUnavailableError);
    for (const char* codec : {"dnxhd", "hevc"}) {
        info.codec_name = codec;
        info.pix_fmt = "yuv444p12le";
        EXPECT_EQ(plan_decode(info, {}, 4, true).bit_depth, 12) << codec;
        info.pix_fmt = "yuva444p12le";
        EXPECT_THROW(plan_decode(info, {}, 4, true), GpuDecodeUnavailableError) << codec;
    }
    EXPECT_THROW(plan_decode(clip("h264", "yuv444p12le"), {}, 4, true), GpuDecodeUnavailableError);
}

void expect_refusal(const DecodePlan& plan, std::string_view decoder, const char* reason) {
    EXPECT_EQ(decoder_supports(0, plan, decoder), std::pair(false, std::string(reason))) << decoder;
}

TEST(GpuFrames, ProResProfilesDetermineOutputDepthAndChroma) {
    auto info = clip("prores", "yuv422p10le");
    info.path = "film.mov";
    info.format_name = "mov,mp4,m4a,3gp,3g2,mj2";
    info.profile = "HQ";
    constexpr std::size_t luma = 1920 * 1080 * 2;
    const DecodePlan plan = plan_decode(info, {}, 6);
    expect_refusal(plan, nvidia_decoder, "prores is not decoded by the nvidia decoder");
    EXPECT_EQ(plan.frame_bytes(), luma * 3 / 2);
    EXPECT_TRUE(plan.makes_chroma());
    const DecodePlan kept = plan_decode(info, {}, 6, false, {}, "bicubic", true);
    EXPECT_EQ(kept.frame_bytes(), luma * 2);
    EXPECT_FALSE(kept.makes_chroma());
    EXPECT_FALSE(plan_decode(info, {}, 6, true).makes_chroma());
    EXPECT_EQ(plan_decode(info, CropBox{1920, 798, 0, 140}).crop_y, 140);
    EXPECT_THROW(plan_decode(info, CropBox{1920, 798, 0, 141}), GpuDecodeUnavailableError);
    EXPECT_THROW(plan_decode(info, CropBox{1920, 799, 0, 140}), GpuDecodeUnavailableError);
    EXPECT_EQ(plan_decode(info, CropBox{1800, 1080, 101, 0}).crop_x, 100);  // 4:2:2 snaps x.
    const auto partner = plan_decode(info, {}, 4, true);
    EXPECT_EQ(partner.shift, 4);
    EXPECT_FALSE(partner.makes_chroma());
    EXPECT_THROW(plan_decode(info, {}, 4, false), GpuDecodeUnavailableError);

    info.pix_fmt = "yuv444p12le";
    EXPECT_THROW(plan_decode(info, {}, 4), GpuDecodeUnavailableError);  // HQ cannot be 4:4:4
    info.profile = "4444";
    EXPECT_THROW(plan_decode(info, {}, 6), GpuDecodeUnavailableError);
    info.field_order = "tt";
    EXPECT_THROW(plan_decode(info, {}, 4), GpuDecodeUnavailableError);
    info.field_order.clear();
    const DecodePlan twelve = plan_decode(info, {}, 4, true);
    EXPECT_EQ(twelve.bit_depth, 12);
    EXPECT_EQ(twelve.frame_bytes(), luma);
    EXPECT_FALSE(twelve.makes_chroma());
    EXPECT_EQ(plan_decode(info, {}, 4, true, std::pair(1280, 720)).frame_bytes(), 1280u * 720 * 2);
    EXPECT_EQ(plan_decode(info, {}, 4, false).frame_bytes(), luma * 3 / 2);
    EXPECT_THROW(plan_decode(info, {}, 4, false, std::pair(1280, 720), "bicubic", true),
                 GpuDecodeUnavailableError);
    info.color_range = "pc";
    EXPECT_THROW(plan_decode(info, {}, 4, false), GpuDecodeUnavailableError);
    info.color_range.clear();
    info.profile = "XQ";
    const DecodePlan full = plan_decode(info, {}, 4, false, {}, "bicubic", true);
    EXPECT_EQ(full.frame_bytes(), luma * 3);
    EXPECT_FALSE(full.makes_chroma());
    info.pix_fmt = "yuva444p12le";
    EXPECT_EQ(plan_decode(info, {}, 4, true).frame_bytes(), luma);
}

TEST(GpuFrames, OtherChromaLayoutsAreDecodedHere) {
    auto info = clip("hevc");
    info.color_range = "pc";
    constexpr std::size_t luma = 1920 * 1080;
    for (const char* codec : {"h264", "hevc", "av1", "vp9", "mpeg2video", "ffv1", "dnxhd"}) {
        SCOPED_TRACE(codec);
        info.codec_name = codec;
        info.pix_fmt = "yuv422p";
        EXPECT_EQ(plan_decode(info, {}).frame_bytes(), luma * 3 / 2);
        EXPECT_EQ(plan_decode(info, {}, 0, false, {}, "bicubic", true).frame_bytes(), luma * 2);
        info.pix_fmt = "yuv444p10le";
        EXPECT_EQ(plan_decode(info, {}, 6, false, {}, "bicubic", true).frame_bytes(), luma * 6);
    }
    info = clip("hevc", "yuv444p10le");
    info.color_range = "pc";
    expect_refusal(plan_decode(info, {}, 6), amd_decoder, "the amd decoder takes 4:2:0 video");
    expect_refusal(plan_decode(clip("hevc", "yuv422p10le"), {}, 6), amd_decoder, "the amd decoder takes 4:2:0 video");
    EXPECT_EQ(plan_decode(info, CropBox{1800, 1080, 100, 0}).crop_x, 100);
    EXPECT_THROW(plan_decode(info, CropBox{1800, 1080, 101, 0}), GpuDecodeUnavailableError);
    EXPECT_THROW(plan_decode(info, CropBox{1801, 1080, 100, 0}), GpuDecodeUnavailableError);
    for (const auto& [pix_fmt, widened] : {std::pair{"yuvj420p", widen_repeat}, std::pair{"yuvj422p", widen_shift},
                                           std::pair{"yuvj444p", widen_shift}}) {
        info.pix_fmt = pix_fmt;
        DecodePlan plan = plan_decode(info, {}, 6);
        widen_to(plan, info, 10);
        EXPECT_EQ(plan.widen, widened) << pix_fmt;
    }
    info.pix_fmt = "yuv444p";
    info.color_space = "gbr";
    EXPECT_THROW(plan_decode(info, {}), GpuDecodeUnavailableError);
}

TEST(GpuFrames, ResolutionTestsRequireValidCropsAndTwoScalingSteps) {
    auto info = clip("hevc");
    const auto refusal = [&](std::optional<CropBox> crop, std::pair<int, int> output = {1920, 1080},
                             int shift = 6) -> std::string {
        try {
            plan_decode(info, crop, shift, true, output);
            return "accepted";
        } catch (const GpuDecodeUnavailableError& error) {
            return error.what();
        }
    };
    // A valid explicit output keeps an empty crop from failing the output-size check instead.
    info.resample_via = std::pair(960, 540);
    const CropBox corner{1800, 800, 120, 280};  // touches the right and bottom edges
    const auto touching = plan_decode(info, corner, 6, true, std::pair(1920, 1080));
    EXPECT_EQ((CropBox{touching.crop_w, touching.crop_h, touching.crop_x, touching.crop_y}), corner);
    for (const CropBox crop : {CropBox{0, 800, 0, 140}, CropBox{1800, 0, 100, 0}, CropBox{1920, 1080, 0, 2},
                               CropBox{1800, 800, -2, 140}, CropBox{1800, 800, 100, -2},
                               CropBox{1800, 800, 122, 280}, CropBox{1800, 800, 120, 282}}) {
        EXPECT_EQ(refusal(crop), "the crop is outside the picture") << crop.as_filter();
    }
    info.height = 0;
    EXPECT_EQ(refusal({}), "the video's size is unknown");
    info.height = 1080;
    EXPECT_EQ(refusal({}, {960, 0}), "the size it is scaled to is empty");
    for (auto via : {std::pair(0, 540), std::pair(960, 0)}) {
        info.resample_via = via;
        EXPECT_EQ(refusal({}), "the size it is scaled to first is empty") << ::testing::PrintToString(via);
    }
    info.resample_via = std::pair(960, 540);
    EXPECT_EQ(refusal(CropBox{1800, 1080, 101, 0}), "a resolution test with an odd crop is scaled by FFmpeg");
    // Native 12-bit luma isolates the two-step limit from the separate 10-to-12-bit conversion limit.
    EXPECT_TRUE(plan_decode(clip("hevc", "yuv420p12le"), {}, 4, true, info.resample_via).scaled());
    for (const char* format : {"yuv420p10le", "yuv420p12le"}) {
        info.pix_fmt = format;
        EXPECT_EQ(refusal({}, {1920, 1080}, 4), "FFmpeg converts this 12-bit comparison") << format;
    }
    info = clip("hevc");
    info.width = 3840;
    info.height = 2160;
    info.resample_via = std::pair(1920, 1080);
    const DecodePlan plan = plan_decode(info, {}, 6, true, std::pair(3840, 2160));
    EXPECT_EQ(std::pair(plan.via_w, plan.via_h), std::pair(1920, 1080));
    EXPECT_TRUE(plan.scaled());  // back at its own size, but scaled on the way
    expect_refusal(plan, intel_decoder, "this decoder does not scale in two steps; FFmpeg scales it");
    info.resample_via = std::pair(32, 18);  // 1/120: a bicubic filter of over 256 taps
    EXPECT_EQ(scaling_refusal(plan_decode(info, {}, 6, true, std::pair(3840, 2160)), "ffmpeg"),
              "so large a downscale is left to FFmpeg, which makes it in two steps");
}

}  // namespace
}  // namespace vml
