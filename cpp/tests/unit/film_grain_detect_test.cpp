#include "vml/film_grain_detect.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include "range_seek_parts.h"
#include "vml/analysis_request.h"
#include "vml/result_json.h"
#include "vml/run_json.h"

namespace vml {
namespace {

std::string bytes(std::string hex) {
    std::erase(hex, ' ');
    std::string out;
    for (std::size_t at = 0; at + 1 < hex.size(); at += 2) {
        out.push_back(static_cast<char>(std::stoi(hex.substr(at, 2), nullptr, 16)));
    }
    return out;
}

// NAL units, as hex, each after a start code (4 bytes for the first, as
// encoders write it, 3 for the rest).
std::string annex_b(std::initializer_list<std::string> nal_units) {
    std::string stream;
    for (const std::string& nal : nal_units) {
        stream += stream.empty() ? bytes("00000001") : bytes("000001");
        stream += bytes(nal);
    }
    return stream;
}

// VVenC's prefix SEI NAL units, as its streams hold them (emulation
// prevention bytes in).
const std::string vvenc_8_bit_grain = "00b9131700b8020afa0681c0e0020afa0d070300082be8341c0e6080";  // --fga 1
const std::string vvenc_grain_without_components = "00b91302008680";  // a 4K --fga 1 encode's first
const std::string vvenc_model_1_grain =                               // --fga 3, which FFmpeg's parser rejects
    "00b9136221f8250a0c0138023b03f07c34dc054008ec0fc1f38490138023b03f07d2974047008ec0fc1f5eed0100023b03f07c0e8541"
    "8e02c580618f090e1402c580618f11180880b1601863c6f683002c580618e03429f0110152700d937ded1c0549c0364f80";
const std::string vvenc_mastering_display = "00b9891833c286c41d4c0bb884d03e803d13404200989680000003000180";
const std::string vvc_sps = "00790000";  // another NAL unit: skipped

TEST(FilmGrainDetect, OnlyActiveBaseLayerPrefixMessagesCount) {
    struct Message {
        const char* codec;
        const char* name;
        std::string hex;
        unsigned grain;
    };
    const Message cases[]{
        {"vvc", "VVenC fga 1", vvenc_8_bit_grain, film_grain_h274},
        {"vvc", "no components", vvenc_grain_without_components, film_grain_h274},
        {"vvc", "VVenC fga 3", vvenc_model_1_grain, film_grain_h274_model_1},
        {"vvc", "cancelled", "00b913018080", 0},
        {"vvc", "suffix", "00c11302008680", 0},
        {"vvc", "layer 1", "01b91302008680", 0},
        {"vvc", "scalable nesting", "00b98505801302008680", 0},
        {"hevc", "prefix", "4e011302008680", film_grain_h274},
        {"hevc", "layer 1", "4e091302008680", 0},
        {"hevc", "suffix", "50011302008680", 0},
        {"h264", "model 1", "061302200080", film_grain_h274_model_1},
        {"hevc", "H.264 SEI type", "061302008680", 0},
        {"vvc", "AFGS1", "00b90405b55890010080", film_grain_afgs1},
        {"vvc", "other AOM", "00b90405b55890020080", 0},
        {"vvc", "HDR10+", "00b90406b5003c00010480", 0},
        {"vvc", "both", "00b90405b5589001001302008680", film_grain_afgs1 | film_grain_h274},
        {"vvc", "truncated size", "00b913100086", 0},
        {"vvc", "truncated type", "00b9ff", 0},
    };
    for (const auto& row : cases) {
        EXPECT_EQ(film_grain_in_annex_b(annex_b({row.hex}), row.codec), row.grain) << row.codec << " " << row.name;
    }
}

TEST(FilmGrainDetect, ScansPastOtherNalsAndEscapedOrExtendedMessages) {
    const auto scan = [](std::initializer_list<std::string> units) {
        return film_grain_in_annex_b(annex_b(units), "vvc");
    };
    EXPECT_EQ(scan({}), 0u);
    EXPECT_EQ(scan({vvc_sps, vvenc_mastering_display}), 0u);
    EXPECT_EQ(scan({vvc_sps, vvenc_8_bit_grain}), film_grain_h274);
    EXPECT_EQ(scan({vvenc_mastering_display, vvenc_grain_without_components}), film_grain_h274);
    EXPECT_EQ(scan({"00b913100086", vvenc_8_bit_grain}), film_grain_h274);
    // Within one SEI, skip the emulation-prevention byte or the 256 bytes of type 300.
    const auto escaped = vvenc_mastering_display.substr(0, vvenc_mastering_display.size() - 2);
    EXPECT_EQ(scan({escaped + "1302008680"}), film_grain_h274);
    EXPECT_EQ(scan({"00b9ff2dff01" + std::string(512, '1') + "1302008680"}), film_grain_h274);
}

// A sequence header OBU with a size field.
std::string sequence_header_obu(const std::string& payload) {
    return bytes("0a") + static_cast<char>(payload.size()) + payload;
}

// Two 1080p encodes and four synthetic AV1 sequence headers. Only flip
// film_grain_params_present, the bit immediately before the trailing one.
TEST(FilmGrainDetect, Av1ReadsTheGrainBitAcrossSequenceHeaderLayouts) {
    struct Header {
        const char* name;
        const char* payload;
        unsigned mask;
    };
    const Header headers[]{
        {"10 bit", "02000042955dfe1b895f2818", 0x10},
        {"8 bit", "02000042955dfe1b895f2058", 0x10},
        {"reduced still", "1a2abbfc376c06", 0x04},
        {"12 bit PQ, timing, model, delay, two operating points",
         "4400000fa400017702e90000000121211014e0280d988010bbeff86faabbd76d09100977", 0x02},
        {"monochrome", "00000042abbfc3730617", 0x02},
        {"sRGB", "20000025577f86e0002021a00c", 0x08},
    };
    for (const auto& header : headers) {
        SCOPED_TRACE(header.name);
        std::string payload = bytes(header.payload);
        const auto scan = [&] {
            return film_grain_in_av1(bytes("1200") + sequence_header_obu(payload) + bytes("32f9af011000"));
        };
        EXPECT_EQ(scan(), film_grain_av1);
        EXPECT_EQ(film_grain_in_av1(bytes("0c00") + payload), film_grain_av1);  // extension, no size
        payload.back() = static_cast<char>(static_cast<unsigned char>(payload.back()) & ~header.mask);
        EXPECT_EQ(scan(), 0u);
    }
}

TEST(FilmGrainDetect, Av1OpensOnlyAtAShownKeyFrameAfterASequenceHeader) {
    const std::string sequence = bytes("1200") + sequence_header_obu(bytes("02000042955dfe1b895f2818"));
    const auto shown = sequence + bytes("32021000");
    EXPECT_TRUE(av1_opens_with_shown_key_frame(shown));
    EXPECT_TRUE(frames_parts::accepts_landing("av1", {shown.begin(), shown.end()}, 30, 30));
    EXPECT_TRUE(av1_opens_with_shown_key_frame(sequence + bytes("1a021000") + bytes("22020000")));
    EXPECT_FALSE(av1_opens_with_shown_key_frame(sequence + bytes("32023000")));  // inter frame
    EXPECT_FALSE(av1_opens_with_shown_key_frame(sequence + bytes("32020000")));  // key frame, not shown
    EXPECT_FALSE(av1_opens_with_shown_key_frame(sequence + bytes("1a0180")));    // show_existing_frame
    EXPECT_FALSE(av1_opens_with_shown_key_frame(bytes("1200") + bytes("32021000")));
    EXPECT_FALSE(av1_opens_with_shown_key_frame(sequence + bytes("3205100000")));  // size past the end
    // A reduced still picture header (still_picture and reduced_still_picture_header set): its frame is shown.
    EXPECT_TRUE(av1_opens_with_shown_key_frame(sequence_header_obu(bytes("1800")) + bytes("32020000")));
}

TEST(FilmGrainDetect, Av1WithoutAWholeSequenceHeaderIsUnknown) {
    EXPECT_EQ(film_grain_in_av1(bytes("1200") + bytes("32021000")), std::nullopt);     // no header
    EXPECT_EQ(film_grain_in_av1(sequence_header_obu(bytes("020000"))), std::nullopt);  // cut short
    EXPECT_EQ(film_grain_in_av1(bytes("0a20020000")), std::nullopt);                   // size past the end
    EXPECT_EQ(film_grain_in_av1(std::string()), std::nullopt);
}

TEST(FilmGrainDetect, TheScanCopiesTheFirstFramesAsTheirStream) {
    VideoInfo info;
    info.path = "clip.mkv";
    info.codec_name = "hevc";
    info.format_name = "matroska,webm";
    const std::vector<std::string> mkv = film_grain_scan_command("ffmpeg", info, true);
    const std::vector<std::string> expected{"ffmpeg", "-nostdin", "-v", "error", "-i", "clip.mkv", "-map", "0:V:0",
                                            "-c:v", "copy", "-frames:v", "3", "-bsf:v", "hevc_mp4toannexb",
                                            "-f", "data", "pipe:1"};
    EXPECT_EQ(mkv, expected);
    // First without the stream analysis, which a copy does not need
    std::vector<std::string> quick = expected;
    quick.insert(quick.begin() + 4, {"-probesize", "32", "-analyzeduration", "0"});
    EXPECT_EQ(film_grain_scan_command("ffmpeg", info), quick);
    info.codec_name = "vvc";
    info.format_name = "vvc";  // a raw stream has its start codes
    const std::vector<std::string> raw = film_grain_scan_command("ffmpeg", info);
    EXPECT_EQ(std::count(raw.begin(), raw.end(), "vvc_mp4toannexb"), 0);
    // Its sequence header named beside it, unless FFmpeg failed so
    const std::string fields = "filter_units=pass_types=15,trace_headers";
    EXPECT_EQ(std::count(raw.begin(), raw.end(), fields), 1);
    info.format_name = "matroska,webm";
    const std::vector<std::string> vvc = film_grain_scan_command("ffmpeg", info);
    EXPECT_EQ(std::count(vvc.begin(), vvc.end(), "vvc_mp4toannexb"), 1);
    EXPECT_EQ(std::count(vvc.begin(), vvc.end(), "vvc_mp4toannexb," + fields), 1);
    const std::vector<std::string> again = film_grain_scan_command("ffmpeg", info, true);
    EXPECT_EQ(std::count(again.begin(), again.end(), "null"), 0);
    info.codec_name = "av1";
    info.format_name = "matroska,webm";
    const std::vector<std::string> av1 = film_grain_scan_command("ffmpeg", info);
    EXPECT_EQ(std::count(av1.begin(), av1.end(), "-bsf:v"), 0);
}

// As FFmpeg 9.0.1 names the field, of the last sequence header; another field's 1 is not it.
TEST(FilmGrainDetect, VvcsPaletteModeIsFoundInItsHeadersFields) {
    const std::string off = "[trace_headers @ 01] 618         sps_palette_enabled_flag    0 = 0\n";
    const std::string on = "[trace_headers @ 01] 618         sps_palette_enabled_flag    1 = 1\r\n";
    const std::string next = "[trace_headers @ 01] 619         sps_act_enabled_flag        1 = 1\n";
    EXPECT_FALSE(palette_in_header_trace(""));
    EXPECT_FALSE(palette_in_header_trace(off + next));
    EXPECT_TRUE(palette_in_header_trace(off + on + next));
    EXPECT_FALSE(palette_in_header_trace(on + off + next));
}

TEST(FilmGrainDetect, OtherCodecsHaveNoneAndAMissingFfmpegLeavesItUnknown) {
    VideoInfo info;
    info.path = "clip.webm";
    info.codec_name = "vp9";
    EXPECT_EQ(scan_stream_start(info, "", CancelToken()).film_grain, 0u);  // not run at all
    info.codec_name = "av2";
    EXPECT_EQ(scan_stream_start(info, "", CancelToken()).film_grain, std::nullopt);
    info.film_grain = film_grain_av2;
    EXPECT_EQ(scan_stream_start(info, "", CancelToken()).film_grain, film_grain_av2);
    info.codec_name = "h264";  // a failed scan cannot inherit stale metadata
    const StreamStart unread = scan_stream_start(info, "no-such-ffmpeg-for-the-test", CancelToken());
    EXPECT_EQ(unread.film_grain, std::nullopt);
    EXPECT_FALSE(unread.monochrome_h264);
}

// chroma_format_idc 0, read from the first SPS past its seq_parameter_set_id
// and its emulation prevention byte; only the High profiles code it.
TEST(FilmGrainDetect, MonochromeH264IsFoundInItsSequenceParameterSet) {
    // x264's High profile, 4:0:0 and 4:2:0 (two encodes of one clip).
    const std::string monochrome = "6764 0028 f365 01e0 19fe 2701 6e12 2004 8000 0003 0080 0000 1807 8c18 cb";
    const std::string colour = "6764 0028 acd9 4078 067f 9701 6e12 2012 8000 0003 0080 0000 1807 8c18 cb";
    const std::string sei = "06 0501 ff80";  // another NAL unit before it: skipped
    EXPECT_TRUE(h264_monochrome_in_annex_b(annex_b({sei, monochrome})));
    EXPECT_FALSE(h264_monochrome_in_annex_b(annex_b({colour})));
    EXPECT_FALSE(h264_monochrome_in_annex_b(annex_b({colour, monochrome})));  // the first SPS
    // Main profile codes no chroma_format_idc: the bits after the id are not one.
    EXPECT_FALSE(h264_monochrome_in_annex_b(annex_b({"674d4028f365"})));
    // An SPS that ends before it says nothing.
    EXPECT_FALSE(h264_monochrome_in_annex_b(annex_b({"67640028"})));
}

// A monochrome video files its scores apart from any made before it was
// known (whose NVIDIA decoding gave unset chroma); others keep theirs.
TEST(FilmGrainDetect, MonochromeH264IsKeptInRunFilesAndTheRecipe) {
    VideoInfo info;
    info.path = "clip.mkv";
    info.codec_name = "h264";
    EXPECT_FALSE(video_from(video_json(info)).monochrome_h264);
    ComparisonRecipe recipe;
    const nlohmann::json others = recipe.identity();
    EXPECT_FALSE(others.contains("monochrome_h264"));
    info.monochrome_h264 = true;
    EXPECT_EQ(video_from(video_json(info)), info);
    recipe.monochrome_h264 = true;
    EXPECT_NE(recipe.identity(), others);
}

// Run files and saved scores keep the kinds by name, only where known.
TEST(FilmGrainDetect, RunFilesKeepTheFilmGrainOnlyWhereItWasRead) {
    VideoInfo info;
    info.path = "clip.mkv";
    info.codec_name = "vvc";
    EXPECT_FALSE(video_json(info).contains("film_grain"));
    EXPECT_FALSE(video_info_to_dict(info).contains("film_grain"));
    EXPECT_EQ(video_from(video_json(info)).film_grain, std::nullopt);
    for (const unsigned kinds : {0u, unsigned(film_grain_h274_model_1 | film_grain_afgs1)}) {
        info.film_grain = kinds;
        EXPECT_EQ(video_from(video_json(info)), info);
        EXPECT_EQ(video_info_from_dict(nlohmann::json(video_info_to_dict(info))).film_grain, kinds);
    }
    EXPECT_EQ(film_grain_names(film_grain_h274 | film_grain_av1), (std::vector<std::string>{"h274", "av1"}));
    EXPECT_EQ(film_grain_from_names({"h274 model 1", "a later kind"}), film_grain_h274_model_1);
}

}  // namespace
}  // namespace vml
