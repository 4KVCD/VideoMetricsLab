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

#include "framecrc_listing.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_frames.h"
#include "vml/joining_thread.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

// Returns the FFmpeg bitstream filter converting packets to Annex B for NAL inspection, or empty if not needed.
std::string_view annex_b_filter(std::string_view codec) {
    return codec == "h264"   ? "h264_mp4toannexb"
           : codec == "hevc" ? "hevc_mp4toannexb"
           : codec == "vvc"  ? "vvc_mp4toannexb"
                             : "";
}

}  // namespace

std::optional<std::vector<ListedKeyframe>> keyframes_from_listing(std::string_view listing, std::string_view packets,
                                                                  std::string_view codec) {
    // Codecs without an Annex B filter rely on FFmpeg's keyframe flag alone and pass no packet bytes.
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
        // Prefer PTS; fall back to DTS for streams (e.g. MPEG-2 / MPEG-4 Part 2) where PTS is absent.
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
    const std::string stream = "0:" + std::string(video_stream);  // Primary video stream (skips attached cover art).
    const std::string frames = std::to_string(count);
    try {
        const TempFile listing_file = TempFile::make<std::runtime_error>(
            std::filesystem::temp_directory_path(), "vml-keyframes-", ".framecrc", "no file for the listing");
        // Use -copyts so timestamps match ffprobe's original stream timestamps.
        std::vector<std::string> command{ffmpeg,    "-hide_banner", "-nostdin", "-y",
                                         "-loglevel", "error",      "-copyts",  "-i",
                                         input_path(video)};
        if (!annex_b.empty()) {  // Pipe Annex B keyframe payloads to stdout for NAL unit parsing.
            command.insert(command.end(), {"-map", stream, "-c:v", "copy", "-bsf:v", filters, "-frames:v", frames,
                                           "-f", "data", "pipe:1"});
        }
        command.insert(command.end(), {"-map", stream, "-c:v", "copy", "-bsf:v", filters, "-frames:v", frames, "-f",
                                       "framecrc", input_path(listing_file.path())});
        // Read raw bytes on a background thread so a full pipe never deadlocks FFmpeg while waiting for exit.
        platform::ChildProcess child = platform::ChildProcess::start(command);
        std::string packets;
        std::atomic<bool> too_big = false;
        bool ended = false;
        int exit_code = 0;
        {
            // Declare reader before the terminate guard so unwinding terminates the child
            // (closing stdout) before ~JoiningThread() joins.
            JoiningThread reader([&child, &packets, &too_big] {
                std::array<char, 1 << 16> buffer;
                while (const std::size_t got = child.read(buffer.data(), buffer.size())) {
                    if (too_big) {
                        continue;  // Keep draining stdout so FFmpeg exits cleanly.
                    }
                    try {
                        packets.append(buffer.data(), got);
                    } catch (const std::bad_alloc&) {
                        too_big = true;
                        std::string().swap(packets);
                    }
                }
            });
            struct TerminateOnExit {
                platform::ChildProcess& process;
                bool armed = true;
                ~TerminateOnExit() {
                    if (armed) process.terminate();
                }
            } guard{child};
            ended = child.wait_for(std::chrono::minutes(1));
            if (!ended) {
                child.terminate();
            }
            exit_code = child.wait_untold();
            guard.armed = false;
        }
        if (!ended || too_big || exit_code != 0) {
            return std::nullopt;
        }
        std::ifstream file(listing_file.path(), std::ios::binary);
        const std::string listing((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        return keyframes_from_listing(listing, packets, codec);
    } catch (const std::runtime_error&) {  // Temp file creation or FFmpeg launch failed.
        return std::nullopt;
    }
}

}  // namespace vml
