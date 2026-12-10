// A stream's packets as FFmpeg copies them out of the file:
// the stream's configuration and its parameter sets, which the reader
// (PacketReader, packet_reader.h) gives the decoder.

#include "packet_reader.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>

#include "decode_plan_parts.h"
#include "vml/annex_b.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/decode_errors.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/hevc.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"

namespace vml {

using namespace frames_parts;

namespace frames_parts {

// Whether a stream's configuration (extradata) is Annex B units, as a raw or
// MPEG-TS stream's is, rather than a configuration record (avcC, hvcC, vvcC).
bool is_annex_b(const std::vector<unsigned char>& extradata) {
    return extradata.size() >= 4 && extradata[0] == 0 && extradata[1] == 0 &&
           (extradata[2] == 1 || (extradata[2] == 0 && extradata[3] == 1));
}

// Whether an H.264, HEVC or VVC packet in Annex B form holds both an SPS and
// a PPS.
bool has_parameter_sets(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    const auto [sps_type, pps_type] = codec == "h264" ? std::pair{7, 8} : codec == "hevc" ? std::pair{33, 34}
                                                                                          : std::pair{15, 16};
    bool sps = false;
    bool pps = false;
    // Each unit starts after a 00 00 01 start code (a 4-byte one ends the same way).
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] == 0 && packet[at + 1] == 0 && packet[at + 2] == 1) {
            const int type = codec == "h264"   ? packet[at + 3] & 0x1F
                             : codec == "hevc" ? hevc_unit::type_of(packet[at + 3])
                                               : packet[at + 4] >> 3;
            sps = sps || type == sps_type;
            pps = pps || type == pps_type;
            at += 2;
        }
    }
    return sps && pps;
}

// The parameter sets of a stream's configuration (`extradata`) as Annex B
// units, for a first packet without them: H.264's (h264_parameter_sets),
// or HEVC's and VVC's when they are Annex B already (from a raw or MPEG-TS
// stream). A configuration record of HEVC or VVC gives nothing: from one,
// mp4toannexb puts the configuration before the first random access picture
// itself.
std::vector<unsigned char> annex_b_parameter_sets(std::string_view codec, const std::vector<unsigned char>& extradata) {
    if (codec == "h264") {
        return h264_parameter_sets(extradata);
    }
    return is_annex_b(extradata) ? extradata : std::vector<unsigned char>();
}

// The video stream's configuration (FFmpeg's extradata), as ffprobe shows
// it; empty when there is none or it cannot be read.
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-show_entries", "stream=extradata",
                                   "-show_data", "-of", "default=noprint_wrappers=1", input_path(video)});
    const std::optional<platform::ProcessOutput> output =
        platform::finished_program(command, std::chrono::seconds(60));
    if (!output) {
        return {};
    }
    const auto is_hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    const auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    std::vector<unsigned char> data;
    for (const std::string_view listed : python_splitlines(output->standard_output)) {
        // A line of the dump: "00000010: 0160 0000 0300 0000  .`......".
        const std::string_view line = python_strip(listed);
        if (line.size() < 10 || !std::all_of(line.begin(), line.begin() + 8, is_hex) || line.substr(8, 2) != ": ") {
            continue;
        }
        std::string hex;
        for (std::size_t at = 10;;) {
            std::size_t run = 0;
            while (run < 4 && at + run < line.size() && is_hex(line[at + run])) {
                ++run;
            }
            if (run < 2) {
                break;
            }
            hex.append(line.substr(at, run));
            at += run;
            if (at < line.size() && line[at] == ' ') {
                ++at;
            }
        }
        for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
            data.push_back(static_cast<unsigned char>(nibble(hex[i]) * 16 + nibble(hex[i + 1])));
        }
    }
    return data;
}

// The part of the stream's configuration a decoder is given besides the
// packets: AV1's sequence header OBUs (its av1C box without the box's own
// 4-byte header, as FFmpeg's NVDEC decoder gives them to NVIDIA's parser),
// or FFV1's configuration record (which a version 3 stream needs to read its
// frames).
std::vector<unsigned char> configuration(const std::string& ffprobe, const std::filesystem::path& video,
                                         std::string_view codec) {
    if (codec == "av1") {
        std::vector<unsigned char> data = extradata(ffprobe, video);
        if (data.size() > 4 && (data[0] & 0x80)) {
            return std::vector<unsigned char>(data.begin() + 4, data.end());
        }
        return {};
    }
    return codec == "ffv1" ? extradata(ffprobe, video) : std::vector<unsigned char>();
}

// The last closed-loop keyframe of AV2 video `video` at or before picture
// `picture` (a unit's number, av2_stream.h): where a decoding that must give
// that picture starts. No form indexes its keyframes: av2::closed_keyframes
// scans for them. The units come in decoding order, but a closed-loop
// keyframe's picture is shown before any later unit's, so its number is its
// picture's. Nothing where none is; throws GpuDecodeFailedError where the
// video cannot be read.
std::optional<av2::TemporalUnit> av2_keyframe_at_or_before(const std::filesystem::path& video, long long picture) {
    std::shared_ptr<const std::vector<av2::TemporalUnit>> keyframes;
    try {
        keyframes = av2::closed_keyframes(video);
    } catch (const av2::Av2StreamError& error) {
        throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
    }
    const auto after =
        std::upper_bound(keyframes->begin(), keyframes->end(), picture,
                         [](long long number, const av2::TemporalUnit& unit) { return number < unit.number; });
    if (after == keyframes->begin()) {
        return std::nullopt;
    }
    return *std::prev(after);
}

}  // namespace frames_parts

std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options) {
    const Codec* found = find_codec(codec);
    if (found == nullptr) {
        throw std::invalid_argument(std::string(codec) + " is not decoded here");
    }
    std::vector<std::string> filters;
    if (!found->filters.empty()) {
        filters = {"-bsf:v", std::string(found->filters)};
    }
    const std::string stream = "0:" + std::string(video_stream);
    // -y: the listing's pipe already exists (this process serves it).
    // -copyinkf copies every packet, as a decoder would be given them (the
    // reader checks that the first is a keyframe).
    std::vector<std::string> command{ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "warning"};
    append(command, input_options);
    command.insert(command.end(), {"-i", input_path(video), "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-f", "data", "pipe:1", "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-flush_packets", "1", "-f", "framecrc", listing_pipe});
    return command;
}

}  // namespace vml
