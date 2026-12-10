// Previews where FFmpeg cannot seek (crop_previews.h): a raw stream read from bytes
// partway through, and any video decoded in one pass from its start.

#include "crop_previews.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "crop_detect_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/ffmpeg_tools.h"
#include "vml/hardware_decoding.h"
#include "vml/hevc.h"
#include "vml/platform/system.h"

namespace vml {

using namespace crop_parts;

namespace {

// The frame of a raw stream (VideoInfo::timed_raw), or of a video decoded
// from its start (sample_from_the_start_if_too_few), HandBrake judges for
// each preview starting at `times`: the second from the first at or after
// its time (a frame's time its number over the frame rate, the time to the
// millisecond as -ss takes it, from the video's start); for a video of
// unknown duration, every second one of its first pictures.
std::vector<long long> preview_frames(const VideoInfo& info, const std::vector<double>& times) {
    std::vector<long long> frames;
    if (times.empty()) {
        for (int i = 1; i < unknown_duration_pictures; i += 2) {
            frames.push_back(i);
        }
        return frames;
    }
    for (const double time : times) {
        // The first frame at or after the time, against the rounding of the product
        const double millisecond = std::nearbyint(time * 1000) / 1000;
        frames.push_back(static_cast<long long>(std::ceil(millisecond * info.fps - 1e-6)) + 1);
    }
    return frames;
}

// Whether a raw stream can be read from a byte partway through
// (run_byte_previews): its format marks where each picture starts (start
// codes, JPEG markers) and its decoder waits for a picture it can decode on
// its own. Started at 30% and 60% of a file, these gave only right pictures;
// AV1's OBUs and EVC gave none, and H.263's and H.261's decoders broken ones.
bool reads_from_a_byte(const VideoInfo& info) {
    static const std::set<std::string, std::less<>> formats{"h264",  "hevc",      "vvc",  "mpegvideo",
                                                            "mjpeg", "jpeg_pipe", "dirac"};
    return formats.contains(info.format_name);
}

// A stretch of a file's bytes: [first, end), an end of 0 running to the
// file's end.
using ByteRange = std::pair<std::uintmax_t, std::uintmax_t>;

// Whether an HEVC unit that holds no picture ends the access unit before it
// rather than starting the next (H.265 7.4.2.4.4): end of sequence or of
// bitstream, filler data, suffix SEI, and the reserved and unspecified types
// allowed only after a picture's slices (Dolby Vision's 62 and 63 among them).
bool ends_access_unit(int type) {
    return (type >= 36 && type <= 38) || type == 40 || (type >= 45 && type <= 47) || type >= 56;
}

// One unit of an HEVC stream: where its start code begins in the file, its
// type and layer, and for a slice, whether it is its picture's first.
struct HevcUnit {
    std::uintmax_t position = 0;
    int type = 0;
    int layer = 0;
    bool first_slice = false;
};

// Hands each unit of an HEVC stream (H.265 Annex B: each after a 00 00 01
// start code, which the stream's bytes hold nowhere else) from byte `from`
// of its file to `visit`, in order, until `visit` returns false or the file
// ends. A file that cannot be read has no units.
void walk_hevc_units(const std::filesystem::path& path, std::uintmax_t from, const CancelToken& cancel,
                     const std::function<bool(const HevcUnit&)>& visit) {
    std::ifstream file(path, std::ios::binary);
    if (!file.seekg(static_cast<std::streamoff>(from))) {
        return;
    }
    constexpr std::string_view start_code("\0\0\1", 3);
    // A start code, the unit's two header bytes, and a slice header's first.
    constexpr std::size_t head = 6;
    std::string buffer;  // the file's bytes from buffer_at
    std::uintmax_t buffer_at = from;
    std::string chunk(std::size_t{1} << 20, '\0');
    while (file) {
        cancel.throw_if_cancelled();
        file.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        buffer.append(chunk, 0, static_cast<std::size_t>(file.gcount()));
        for (std::size_t at = buffer.find(start_code); at != std::string::npos && at + head <= buffer.size();
             at = buffer.find(start_code, at + start_code.size())) {
            const auto byte = [&buffer, at](std::size_t index) {
                return static_cast<int>(static_cast<unsigned char>(buffer[at + index]));
            };
            const HevcUnit unit{buffer_at + at, hevc_unit::type_of(byte(3)), hevc_unit::layer_of(byte(3), byte(4)),
                                (byte(5) & 0x80) != 0};
            if (!visit(unit)) {
                return;
            }
        }
        // Every start code beginning before the last five bytes has been
        // handed on; one beginning in them is completed by the next read.
        const std::size_t kept = std::min(buffer.size(), head - 1);
        buffer_at += buffer.size() - kept;
        buffer.erase(0, buffer.size() - kept);
    }
}

// The bytes of an HEVC stream's parameter sets (VPS, SPS, PPS) from before
// its first picture, each from its start code to the next unit's, adjoining
// ones as one range; nothing for a stream with no picture.
std::vector<ByteRange> hevc_parameter_sets(const std::filesystem::path& path, const CancelToken& cancel) {
    std::vector<ByteRange> ranges;
    std::optional<std::uintmax_t> parameter_set;  // where the one before this unit began
    bool picture = false;
    walk_hevc_units(path, 0, cancel, [&](const HevcUnit& unit) {
        if (parameter_set) {
            if (!ranges.empty() && ranges.back().second == *parameter_set) {
                ranges.back().second = unit.position;
            } else {
                ranges.emplace_back(*parameter_set, unit.position);
            }
            parameter_set.reset();
        }
        if (unit.type <= hevc_unit::last_picture) {
            picture = true;
            return false;
        }
        if (unit.type >= hevc_unit::first_parameter_set && unit.type <= hevc_unit::last_parameter_set) {
            parameter_set = unit.position;
        }
        return true;
    });
    return picture ? ranges : std::vector<ByteRange>{};
}

// Where the access unit of the first random access picture (IDR, CRA or
// BLA) of an HEVC stream's base layer at or after byte `from` begins: at its
// first slice, or at the units before it that belong to it (a delimiter,
// parameter sets, SEI). Nothing when there is none.
std::optional<std::uintmax_t> hevc_random_access(const std::filesystem::path& path, std::uintmax_t from,
                                                 const CancelToken& cancel) {
    std::optional<std::uintmax_t> found;
    std::optional<std::uintmax_t> access_unit;  // the first unit since the last picture's
    walk_hevc_units(path, from, cancel, [&](const HevcUnit& unit) {
        if (unit.type <= hevc_unit::last_picture) {
            if (unit.layer == 0 && unit.first_slice && unit.type >= hevc_unit::first_random_access &&
                unit.type <= hevc_unit::last_random_access) {
                found = access_unit.value_or(unit.position);
                return false;
            }
            access_unit.reset();
        } else if (ends_access_unit(unit.type)) {
            access_unit.reset();
        } else if (!access_unit) {
            access_unit = unit.position;
        }
        return true;
    });
    return found;
}

// FFmpeg's input made of the byte ranges `parts` of the file `path`, one
// after the other (its concat and subfile protocols).
std::string pieced_input(const std::string& path, const std::vector<ByteRange>& parts) {
    std::string input;
    for (const auto& [first, end] : parts) {
        input += (input.empty() ? "concat:" : "|") + std::string("subfile,,start,") + std::to_string(first) + ",end," +
                 std::to_string(end) + ",,:" + path;
    }
    return input;
}

// The command that decodes a raw stream's preview from `input` (the input
// options and -i): its first `frames` pictures from there.
std::vector<std::string> byte_preview_command(const std::string& ffmpeg, const std::vector<std::string>& input,
                                              int frames, const std::optional<std::string>& hwaccel,
                                              const BeforeSampling& before) {
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-nostats"});
    const std::vector<std::string> decoding = hwaccel_args(hwaccel);
    append(command, decoding);
    append(command, input);
    command.insert(command.end(), {"-map", "0:" + std::string(video_stream), "-frames:v", std::to_string(frames), "-vf",
                                   before.luma(hwaccel)});
    append(command, luma_output);
    return command;
}

// The command that decodes a video's preview frames `frames` (in order, each
// once) in one pass from its start, for a raw stream that cannot be read from
// a byte partway (reads_from_a_byte), or a video whose previews found no
// picture partway through (its only keyframe its first): select picks them
// out, and the pass stops after the last (trim).
std::vector<std::string> raw_previews_command(const std::string& ffmpeg, const VideoInfo& info,
                                              const std::vector<long long>& frames,
                                              const std::optional<std::string>& hwaccel,
                                              const BeforeSampling& before) {
    std::string picked;
    for (const long long frame : frames) {
        picked += (picked.empty() ? "" : "+") + std::string("eq(n\\,") + std::to_string(frame) + ")";
    }
    const std::string filters = "trim=end_frame=" + std::to_string(frames.back() + 1) + ",select=gt(" + picked +
                                "\\,0)," + before.luma(hwaccel);
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-nostats"});
    const std::vector<std::string> decoding = hwaccel_args(hwaccel);
    append(command, decoding);
    const std::vector<std::string> input = info.input_options();
    append(command, input);
    command.insert(command.end(), {as_stored, "-i", platform::path_text(info.path), "-map", "0:" + std::string(video_stream),
                                   "-vf", filters});
    append(command, luma_output);
    return command;
}

// The previews of a raw stream, each started from a byte partway through,
// and why any failed: FFmpeg cannot seek in a stream without timestamps (-ss
// lands on no picture), so each starts at the share of the file its time is
// of the video, and is its first pictures decoded from there. A preview that
// decoded no picture (none after its byte, past the stream's last keyframe)
// has none.
std::pair<std::vector<Pictures>, std::vector<std::string>> run_byte_previews(
    const std::string& ffmpeg, const VideoInfo& info, std::uintmax_t file_bytes, const std::vector<double>& times,
    const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before) {
    const std::string path = platform::path_text(info.path);
    // An HEVC stream's previews start at a random access picture, after the
    // parameter sets from before its first picture: x265 writes them only
    // there unless told to repeat them (--repeat-headers), and a preview
    // without them decodes nothing. ('|' in the path would split the input.)
    const bool hevc = info.format_name == "hevc";
    std::vector<ByteRange> parameter_sets;
    if (hevc) {
        parameter_sets = hevc_parameter_sets(info.path, cancel);
        if (parameter_sets.empty() || path.find('|') != std::string::npos) {
            return {};
        }
    }
    std::vector<Pictures> previews;
    std::vector<std::string> failures;
    for (const double time : times) {
        const auto offset = static_cast<std::uintmax_t>(static_cast<double>(file_bytes) * time / info.duration);
        std::vector<std::string> input = info.input_options();
        if (hevc) {
            const std::optional<std::uintmax_t> access = hevc_random_access(info.path, offset, cancel);
            if (!access) {
                break;  // none after this preview's byte, so none after a later one's
            }
            std::vector<ByteRange> parts = parameter_sets;
            parts.emplace_back(*access, 0);
            input.insert(input.begin(), {"-f", "hevc"});
            input.insert(input.end(), {as_stored, "-i", pieced_input(path, parts)});
        } else {
            input.insert(input.end(), {"-skip_initial_bytes", std::to_string(offset), as_stored, "-i", path});
        }
        try {
            previews.push_back(run_detection(
                [&](const std::optional<std::string>& attempt) {
                    return byte_preview_command(ffmpeg, input, 2, attempt, before);
                },
                path, cancel, hwaccel, 60s));
        } catch (const CropDetectError& error) {
            failures.emplace_back(error.what());
        }
    }
    return {previews, failures};
}

// Each preview of a video from one pass from its start
// (raw_previews_command): the picture judged of each, by its frame number.
std::vector<Pictures> run_raw_previews(const std::string& ffmpeg, const VideoInfo& info,
                                       const std::vector<double>& times, const CancelToken& cancel,
                                       std::optional<std::string>& hwaccel, const BeforeSampling& before) {
    const std::vector<long long> wanted = preview_frames(info, times);
    std::vector<long long> frames = wanted;  // each once, in order (previews of a short video share frames)
    std::sort(frames.begin(), frames.end());
    frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
    // A minute, and a tenth of a second for each frame the pass decodes: a
    // bound against a pass that hangs, which a slow decoder (4K VVC in
    // software) stays well inside.
    const std::chrono::seconds limit = 60s + std::chrono::seconds(frames.back() / 10);
    const std::string path = platform::path_text(info.path);
    const Pictures picked = run_detection(
        [&](const std::optional<std::string>& attempt) {
            return raw_previews_command(ffmpeg, info, frames, attempt, before);
        },
        path, cancel, hwaccel, limit);
    // The pictures come in the frames' order, those past the stream's end
    // missing: each preview's is its frame's
    std::vector<Pictures> previews;
    for (const long long frame : wanted) {
        Pictures preview{picked.width, picked.height, {}, {}, {}};
        const auto found = std::lower_bound(frames.begin(), frames.end(), frame);
        const auto at = static_cast<std::size_t>(found - frames.begin());
        if (at < picked.edges.size()) {
            preview.edges.push_back(picked.edges[at]);
        }
        previews.push_back(std::move(preview));
    }
    return previews;
}

}  // namespace

namespace crop_parts {

// How many of `previews` decoded a picture.
std::size_t decoded_previews(const std::vector<Pictures>& previews) {
    return static_cast<std::size_t>(
        std::count_if(previews.begin(), previews.end(), [](const Pictures& p) { return !p.edges.empty(); }));
}

// Takes `previews` again in one pass from the start (run_raw_previews),
// their failures with them, where fewer than fewest_judged of them decoded
// a picture from partway through: a stream whose only keyframe is its first
// (or, raw, whose parameter sets are only at its start) gives none from
// there, as its decoder shows no picture before a keyframe. Returns whether
// that pass gave the previews.
bool sample_from_the_start_if_too_few(const std::string& ffmpeg, const VideoInfo& info,
                                      const std::vector<double>& times, const CancelToken& cancel,
                                      std::optional<std::string>& hwaccel, const BeforeSampling& before,
                                      std::vector<Pictures>& previews, std::vector<std::string>& failures) {
    if (decoded_previews(previews) >= fewest_judged) {
        return false;
    }
    logger.info("Black bars in " + platform::path_text(info.path.filename()) +
                ": sampling in one pass from the start, as too few previews could start partway through");
    failures.clear();
    try {
        previews = run_raw_previews(ffmpeg, info, times, cancel, hwaccel, before);
        return true;
    } catch (const CropDetectError& error) {
        failures.emplace_back(error.what());  // the previews from partway stand
        return false;
    }
}

// The previews of a raw stream: from bytes partway where the stream allows
// it (a pass from the start reaches the last preview only after decoding
// nine tenths of the video: for a 4K VVC film, still not there after 21
// minutes), else in one pass from the start. The first preview, from the
// first byte, always decodes: fewer than fewest_judged decoded from bytes
// says the stream cannot be read from partway (its only keyframe its first,
// or its parameter sets only at its start).
std::pair<std::vector<Pictures>, std::vector<std::string>> sample_raw_stream(
    const std::string& ffmpeg, const VideoInfo& info, const std::vector<double>& times, const CancelToken& cancel,
    std::optional<std::string>& hwaccel, const BeforeSampling& before) {
    std::vector<Pictures> previews;
    std::vector<std::string> failures;
    std::error_code unknown;
    const std::uintmax_t file_bytes = std::filesystem::file_size(info.path, unknown);
    if (reads_from_a_byte(info) && !unknown && !times.empty()) {
        std::tie(previews, failures) = run_byte_previews(ffmpeg, info, file_bytes, times, cancel, hwaccel, before);
    }
    sample_from_the_start_if_too_few(ffmpeg, info, times, cancel, hwaccel, before, previews, failures);
    return {previews, failures};
}

}  // namespace crop_parts

}  // namespace vml
