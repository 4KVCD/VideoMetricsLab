#include "vml/keyframe_listing.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <new>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "framecrc_listing.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_frames.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

// The filter that gives a codec's packets in Annex B form (start codes
// before NAL units, as a raw stream has them); none for the codecs whose
// keyframes are told by FFmpeg's flag alone.
std::string_view annex_b_filter(std::string_view codec) {
    return codec == "h264"   ? "h264_mp4toannexb"
           : codec == "hevc" ? "hevc_mp4toannexb"
           : codec == "vvc"  ? "vvc_mp4toannexb"
                             : "";
}

}  // namespace

std::optional<std::vector<ListedKeyframe>> keyframes_from_listing(std::string_view listing, std::string_view packets,
                                                                  std::string_view codec) {
    // Without NAL units to read, only the listing: each packet a keyframe, and no bytes.
    const bool read_bytes = !annex_b_filter(codec).empty();
    long long tb_num = 0;
    long long tb_den = 0;
    std::vector<ListedKeyframe> keyframes;
    std::size_t at = 0;
    std::istringstream lines{std::string(listing)};
    for (std::string line; framecrc::next_line(lines, line);) {
        if (const auto time_base = framecrc::time_base_of(line)) {
            tb_num = python_int(time_base->first).value_or(0);
            tb_den = python_int(time_base->second).value_or(0);
            continue;
        }
        const std::optional<framecrc::Packet> listed = framecrc::packet_of(line);
        if (!listed) {
            continue;
        }
        ListedKeyframe keyframe;
        if (read_bytes) {
            const std::optional<long long> size = python_int(listed->size);
            if (!size || *size < 0 || static_cast<std::size_t>(*size) > packets.size() - at) {
                return std::nullopt;
            }
            const std::vector<std::uint8_t> packet(packets.begin() + static_cast<std::ptrdiff_t>(at),
                                                   packets.begin() + static_cast<std::ptrdiff_t>(at + *size));
            at += static_cast<std::size_t>(*size);
            keyframe.kind = keyframe_kind(codec, packet);
        } else {
            keyframe.kind = "keyframe";
        }
        // Its presentation time, or where it has none its decoding time (an MPEG-2 or MPEG-4 Part 2 stream's
        // pictures, some of which only the latter has).
        const std::optional<long long> pts = framecrc::time_in(listed->pts);
        const std::optional<long long> time = pts ? pts : framecrc::time_in(listed->dts);
        if (time && tb_num > 0 && tb_den > 0) {
            keyframe.time = static_cast<double>(*time) * static_cast<double>(tb_num) / static_cast<double>(tb_den);
        }
        keyframes.push_back(std::move(keyframe));
    }
    if (read_bytes && at != packets.size()) {
        return std::nullopt;
    }
    return keyframes;
}

std::optional<std::vector<ListedKeyframe>> first_keyframes(const std::string& ffmpeg, const std::filesystem::path& video,
                                                           std::string_view codec, int count) {
    const std::string_view annex_b = annex_b_filter(codec);
    std::string filters = "noise=drop=not(key)";
    if (!annex_b.empty()) {
        filters += "," + std::string(annex_b);
    }
    const std::string stream = "0:" + std::string(video_stream);  // the video the app reads, past cover art
    const std::string frames = std::to_string(count);
    try {
        const TempFile listing_file = TempFile::make<std::runtime_error>(
            std::filesystem::temp_directory_path(), "vml-keyframes-", ".framecrc", "no file for the listing");
        // -copyts: the file's own times, as ffprobe gives them, not counted from its start.
        std::vector<std::string> command{ffmpeg,    "-hide_banner", "-nostdin", "-y",
                                         "-loglevel", "error",      "-copyts",  "-i",
                                         input_path(video)};
        if (!annex_b.empty()) {  // the keyframes' bytes, for their NAL units
            command.insert(command.end(), {"-map", stream, "-c:v", "copy", "-bsf:v", filters, "-frames:v", frames,
                                           "-f", "data", "pipe:1"});
        }
        command.insert(command.end(), {"-map", stream, "-c:v", "copy", "-bsf:v", filters, "-frames:v", frames, "-f",
                                       "framecrc", input_path(listing_file.path())});
        // Read as bytes (run_program reads lines, which changes them), on a thread of its own so that a full
        // pipe never holds FFmpeg up while this one waits for it to end.
        platform::ChildProcess child = platform::ChildProcess::start(command);
        std::string packets;
        std::atomic<bool> too_big = false;
        std::thread reader([&child, &packets, &too_big] {
            std::array<char, 1 << 16> buffer;
            while (const std::size_t got = child.read(buffer.data(), buffer.size())) {
                if (too_big) {
                    continue;  // drained, so that FFmpeg ends as it would
                }
                try {
                    packets.append(buffer.data(), got);
                } catch (const std::bad_alloc&) {
                    too_big = true;
                    std::string().swap(packets);
                }
            }
        });
        const bool ended = child.wait_for(std::chrono::minutes(1));
        if (!ended) {
            child.terminate();
        }
        const int exit_code = child.wait_untold();
        reader.join();
        if (!ended || too_big || exit_code != 0) {
            return std::nullopt;
        }
        std::ifstream file(listing_file.path(), std::ios::binary);
        const std::string listing((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        return keyframes_from_listing(listing, packets, codec);
    } catch (const std::runtime_error&) {  // no listing file, or FFmpeg not started (platform::ProcessError)
        return std::nullopt;
    }
}

}  // namespace vml
