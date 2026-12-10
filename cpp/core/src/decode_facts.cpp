// What the app learns of a file's decoding and keeps for the process
// (decode_facts.h): whether its packets repeat timestamps, and the pairs the
// app's own decoding refused. Each is kept with the file as it was then
// (file_identity: path, size and time): a file replaced under the same name
// (a test video encoded again) is asked again, not given the old file's.

#include "vml/decode_facts.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <mutex>
#include <system_error>

#include "vml/analysis_request.h"
#include "vml/ffmpeg_tools.h"
#include "vml/packet_listing.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

using Pair = std::pair<std::filesystem::path, std::filesystem::path>;

// Each refused pair, with its two files' identities when it was refused.
std::mutex refused_mutex;
std::map<Pair, std::pair<std::string, std::string>>& refused_pairs() {
    static std::map<Pair, std::pair<std::string, std::string>> pairs;
    return pairs;
}

// Whether a file's packets repeat timestamps, with its identity when that was found.
struct RepeatsVerdict {
    bool repeats = false;
    std::string identity;
};
std::mutex repeats_mutex;
std::map<std::filesystem::path, RepeatsVerdict>& repeats_known() {
    static std::map<std::filesystem::path, RepeatsVerdict> known;
    return known;
}

// The verdict on `file` where one was given of it as it is now (`identity`, read before the lock: a slow
// share's stat does not hold up the window's thread behind it); one given of a file since replaced is
// forgotten. With repeats_mutex held, the compare and the erase in one hold.
std::optional<bool> repeats_now(const std::filesystem::path& file, const std::string& identity) {
    std::map<std::filesystem::path, RepeatsVerdict>& known = repeats_known();
    const auto found = known.find(file);
    if (found == known.end()) {
        return std::nullopt;
    }
    if (found->second.identity != identity) {
        known.erase(found);
        return std::nullopt;
    }
    return found->second.repeats;
}

}  // namespace

std::optional<bool> timestamps_repeat_known(const std::filesystem::path& file) {
    {
        const std::lock_guard lock(repeats_mutex);
        if (!repeats_known().contains(file)) {
            return std::nullopt;  // the file is not read for a name never answered
        }
    }
    const std::string identity = file_identity(file);
    const std::lock_guard lock(repeats_mutex);
    return repeats_now(file, identity);
}

void note_timestamps_repeat(const std::filesystem::path& file, bool repeats) {
    std::string identity = file_identity(file);
    const std::lock_guard lock(repeats_mutex);
    repeats_known()[file] = {.repeats = repeats, .identity = std::move(identity)};
}

bool timestamps_repeat_early(const std::string& ffprobe, const std::filesystem::path& file,
                             const std::function<bool()>& stop) {
    // Read before the packets are: a file replaced while they are read is asked again next time.
    std::string identity = file_identity(file);
    {
        const std::lock_guard lock(repeats_mutex);
        if (const std::optional<bool> known = repeats_now(file, identity)) {
            return *known;
        }
    }
    // A file that is not there has no answer either: no process is started to find that out (each would take
    // ~15 ms, and the failure is not remembered).
    if (std::error_code missing; !std::filesystem::exists(file, missing)) {
        return false;
    }
    // ffprobe's packet listing, of the times as stored. Given FFmpeg (Video Compare and stills have only it),
    // the ffprobe beside it; with none there, FFmpeg's framecrc of a stream copy ("stream, dts, pts, duration,
    // size, crc" a packet), whose muxing may have mended some of them. The video stream the app reads (V: not
    // cover art).
    std::string tool = ffprobe;
    const std::filesystem::path given = platform::path_from_text(ffprobe);
    const std::string program = ascii_lower(platform::path_text(given.stem()));
    if (program.find("ffprobe") == std::string::npos && program.find("ffmpeg") != std::string::npos) {
        std::string stem = platform::path_text(given.stem());
        stem.replace(ascii_lower(stem).find("ffmpeg"), 6, "ffprobe");
        const std::filesystem::path beside =
            given.parent_path() / platform::path_from_text(stem + platform::path_text(given.extension()));
        std::error_code missing;
        if (given.has_parent_path() ? std::filesystem::exists(beside, missing)
                                    : platform::find_on_path(platform::path_text(beside)).has_value()) {
            tool = platform::path_text(beside);
        }
    }
    const bool probe = ascii_lower(platform::path_text(platform::path_from_text(tool).stem())).find("ffprobe") !=
                       std::string::npos;
    const std::vector<std::string> command =
        probe ? std::vector<std::string>{tool, "-v", "error", "-select_streams", std::string(video_stream),
                                         "-read_intervals", "%+#240", "-show_entries", "packet=pts", "-of", "csv=p=0",
                                         input_path(file)}
              : std::vector<std::string>{tool, "-v", "error", "-nostdin", "-i", input_path(file), "-map",
                                         "0:" + std::string(video_stream), "-c", "copy", "-frames:v", "240", "-f",
                                         "framecrc", "-"};
    // ffprobe's listing in this process where FFmpeg here reads the file as it does (list_packets_here)
    std::optional<std::string> listed;
    if (probe) {
        PacketListing listing;
        listing.film_grain_option = false;
        listing.read_intervals = "%+#240";
        listing.entries = {"pts"};
        listed = packets_listed_here(file, {}, listing, [&stop] { return stop && stop(); });
        if (!listed && stop && stop()) {
            return false;  // stopped: no answer
        }
    }
    if (!listed) {
        std::optional<platform::ProcessOutput> output;
        try {
            platform::ProcessOutput read = platform::run_program(command, std::chrono::seconds(20), {}, stop);
            if (!read.timed_out && !read.stopped) {
                output = std::move(read);
            }
        } catch (const platform::ProcessError&) {
            // not started: no answer
        }
        if (!output || output->exit_code != 0) {
            return false;  // no answer: asked again next time, not remembered as one
        }
        listed = std::move(output->standard_output);
    }
    std::vector<long long> times;
    std::istringstream lines(*listed);
    for (std::string line; std::getline(lines, line);) {
        if (!probe) {
            if (line.starts_with("#")) {
                continue;
            }
            // The third field: the packet's presentation time.
            std::size_t at = 0;
            for (int field = 0; field < 2 && at != std::string::npos; ++field) {
                at = line.find(',', at);
                at = at == std::string::npos ? at : at + 1;
            }
            if (at == std::string::npos) {
                continue;
            }
            const std::size_t end = line.find(',', at);
            line = line.substr(at, end == std::string::npos ? std::string::npos : end - at);
        }
        const std::string_view value = python_strip(line);
        if (value.empty() || !std::all_of(value.begin(), value.end(), [](char c) {
                return (c >= '0' && c <= '9') || c == '-';
            })) {
            continue;  // N/A: a raw stream's, or a packet without one
        }
        const long long time = std::stoll(std::string(value));
        if (time != std::numeric_limits<long long>::min()) {  // framecrc's way of saying none
            times.push_back(time);
        }
    }
    // A time repeated where a frame's time is missing beside it: two pictures put on one time and the next
    // time left empty, as a broken stream copy leaves them. Not two fields of a picture coded apart, which
    // share a time with none missing, nor a variable frame rate, which repeats none.
    std::ranges::sort(times);
    bool repeats = false;
    const auto distinct_end = std::unique(times.begin(), times.end());
    const auto repeated = static_cast<long long>(times.size()) - (distinct_end - times.begin());
    if (repeated > 0 && distinct_end - times.begin() >= 3) {
        std::vector<long long> gaps;
        for (auto it = times.begin(); it + 1 != distinct_end; ++it) {
            gaps.push_back(*(it + 1) - *it);
        }
        std::vector<long long> sorted_gaps = gaps;
        std::ranges::nth_element(sorted_gaps, sorted_gaps.begin() + static_cast<std::ptrdiff_t>(sorted_gaps.size() / 2));
        const long long usual = sorted_gaps[sorted_gaps.size() / 2];
        repeats = usual > 0 && std::ranges::any_of(gaps, [usual](long long gap) { return 2 * gap >= 3 * usual; });
    }
    const std::lock_guard lock(repeats_mutex);
    repeats_known()[file] = {.repeats = repeats, .identity = std::move(identity)};
    return repeats;
}

bool packets_repeat_timestamps(const std::string& ffprobe, const std::filesystem::path& source,
                               const std::filesystem::path& distorted) {
    return timestamps_repeat_early(ffprobe, source) || timestamps_repeat_early(ffprobe, distorted);
}

void note_app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted) {
    std::pair identities{file_identity(source), file_identity(distorted)};
    const std::lock_guard lock(refused_mutex);
    refused_pairs()[{source, distorted}] = std::move(identities);
}

bool app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted) {
    {
        const std::lock_guard lock(refused_mutex);
        if (!refused_pairs().contains({source, distorted})) {
            return false;  // the files are not read for a pair never refused, as almost every pair is
        }
    }
    // Read outside the lock, as timestamps_repeat_known does; then compared, and erased, in one hold.
    const std::pair identities{file_identity(source), file_identity(distorted)};
    const std::lock_guard lock(refused_mutex);
    std::map<Pair, std::pair<std::string, std::string>>& pairs = refused_pairs();
    const auto found = pairs.find({source, distorted});
    if (found == pairs.end()) {
        return false;
    }
    if (found->second != identities) {
        pairs.erase(found);  // either file replaced since: the app's decoding is tried again
        return false;
    }
    return true;
}

}  // namespace vml
