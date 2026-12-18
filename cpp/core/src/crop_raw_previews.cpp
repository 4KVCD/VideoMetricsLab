// Preview sampling for unseekable/raw streams (crop_previews.h): byte-offset
// sampling for Annex-B/marker streams, and single-pass-from-start fallback.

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

// Computes target frame indices for each preview time (second frame at or after
// each timestamp, or every odd frame of the first 20 when duration is unknown).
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

// Returns true for raw formats with start codes/markers that decode cleanly
// from arbitrary byte offsets (excludes AV1 OBUs, EVC, H.261, H.263).
bool reads_from_a_byte(const VideoInfo& info) {
    static const std::set<std::string, std::less<>> formats{"h264",  "hevc",      "vvc",  "mpegvideo",
                                                            "mjpeg", "jpeg_pipe", "dirac"};
    return formats.contains(info.format_name);
}

// Half-open byte range [first, end); end == 0 means through EOF.
using ByteRange = std::pair<std::uintmax_t, std::uintmax_t>;

// Parsed HEVC Annex-B NAL unit header metadata.
struct HevcUnit {
    std::uintmax_t position = 0;
    int type = 0;
    int layer = 0;
    bool first_slice = false;
};

// Scans HEVC Annex-B NAL units (00 00 01 start codes) starting at byte `from`,
// invoking `visit` until it returns false or EOF.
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
    // Keep the trailing (head - 1) bytes across chunk boundaries in case a start code straddles reads.
        const std::size_t kept = std::min(buffer.size(), head - 1);
        buffer_at += buffer.size() - kept;
        buffer.erase(0, buffer.size() - kept);
    }
}

// Collects byte ranges of leading HEVC parameter sets (VPS/SPS/PPS) before the
// first picture, merging adjacent ranges. Returns empty if no picture is found.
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

// Finds the start offset of the first base-layer HEVC random-access unit
// (IDR/CRA/BLA, including leading AUD/parameter sets/SEI) at or after `from`.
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
        } else if (!hevc_unit::starts_access_unit(unit.type)) {
            access_unit.reset();
        } else if (!access_unit) {
            access_unit = unit.position;
        }
        return true;
    });
    return found;
}

// Builds an FFmpeg concat+subfile URL concatenating byte ranges `parts` of `path`.
std::string pieced_input(const std::string& path, const std::vector<ByteRange>& parts) {
    std::string input;
    for (const auto& [first, end] : parts) {
        input += (input.empty() ? "concat:" : "|") + std::string("subfile,,start,") + std::to_string(first) + ",end," +
                 std::to_string(end) + ",,:" + path;
    }
    return input;
}

// Builds a single-pass FFmpeg command selecting specific frame indices from the
// start of the stream (for unseekable or single-keyframe streams).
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

// Samples a raw stream at proportional byte offsets (since -ss cannot seek
// without timestamps). For HEVC, prepends leading parameter sets to each
// random-access point via concat+subfile.
std::pair<std::vector<Pictures>, std::vector<std::string>> run_byte_previews(
    const std::string& ffmpeg, const VideoInfo& info, std::uintmax_t file_bytes, const std::vector<double>& times,
    const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before) {
    const std::string path = platform::path_text(info.path);
    // Prepend leading parameter sets for raw HEVC (x265 omits them mid-stream
    // without --repeat-headers). Paths containing '|' can't use concat:.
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
                    return first_pictures_command(ffmpeg, input, 2, attempt, before);
                },
                path, cancel, hwaccel, 60s));
        } catch (const CropDetectError& error) {
            failures.emplace_back(error.what());
        }
    }
    return {previews, failures};
}

// Decodes all preview frames in one sequential pass from frame 0.
std::vector<Pictures> run_raw_previews(const std::string& ffmpeg, const VideoInfo& info,
                                       const std::vector<double>& times, const CancelToken& cancel,
                                       std::optional<std::string>& hwaccel, const BeforeSampling& before) {
    const std::vector<long long> wanted = preview_frames(info, times);
    std::vector<long long> frames = wanted;  // each once, in order (previews of a short video share frames)
    std::sort(frames.begin(), frames.end());
    frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
    // Timeout: 60s + 0.1s per decoded frame (generous enough for slow 4K software VVC).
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

// Counts previews that decoded at least one picture.
std::size_t decoded_previews(const std::vector<Pictures>& previews) {
    return static_cast<std::size_t>(
        std::count_if(previews.begin(), previews.end(), [](const Pictures& p) { return !p.edges.empty(); }));
}

// Falls back to a single-pass decode from frame 0 if fewer than `fewest_judged`
// previews decoded (e.g. single-keyframe streams). Returns true if replaced.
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

// Samples a raw stream via byte offsets where supported (avoiding a full
// sequential decode), falling back to a single pass from frame 0 if too few decode.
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
