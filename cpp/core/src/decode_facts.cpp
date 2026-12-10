// What the app learns of a file's decoding and keeps for the process
// (decode_facts.h): whether its packets repeat timestamps, and the pairs the
// app's own decoding refused. Each is kept with the file as it was then
// (file_identity: path, size and time): a file replaced under the same name
// (a test video encoded again) is asked again, not given the old file's.

#include "vml/decode_facts.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <sstream>
#include <mutex>
#include <system_error>

#include "framecrc_listing.h"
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

// Whether the program `tool` (a path, or a name on the PATH) has `name` in its file name.
bool is_program(const std::string& tool, std::string_view name) {
    return ascii_lower(platform::path_text(platform::path_from_text(tool).stem())).find(name) != std::string::npos;
}

// The program that lists a file's packets: the ffprobe given, or, given FFmpeg (Video Compare and stills have only
// it), the ffprobe beside it; FFmpeg itself with none there.
std::string packets_tool(const std::string& tool) {
    if (is_program(tool, "ffprobe") || !is_program(tool, "ffmpeg")) {
        return tool;
    }
    const std::filesystem::path given = platform::path_from_text(tool);
    std::string stem = platform::path_text(given.stem());
    stem.replace(ascii_lower(stem).find("ffmpeg"), 6, "ffprobe");
    const std::filesystem::path beside =
        given.parent_path() / platform::path_from_text(stem + platform::path_text(given.extension()));
    std::error_code missing;
    const bool there = given.has_parent_path() ? std::filesystem::exists(beside, missing)
                                               : platform::find_on_path(platform::path_text(beside)).has_value();
    return there ? platform::path_text(beside) : tool;
}

// The presentation times of `file`'s first 240 packets that have one, of the video stream the app reads (V: not cover
// art): ffprobe's, of the times as stored, or FFmpeg's framecrc of a stream copy, whose muxing may have mended some of
// them. Nothing where the program did not answer, or `stop` ended it.
std::optional<std::vector<long long>> first_packet_times(const std::string& tool, const std::filesystem::path& file,
                                                         const std::function<bool()>& stop) {
    const bool probe = is_program(tool, "ffprobe");
    // ffprobe's listing in this process where FFmpeg here reads the file as it does (list_packets_here)
    std::optional<std::string> listed;
    if (probe) {
        PacketListing listing;
        listing.film_grain_option = false;
        listing.read_intervals = "%+#240";
        listing.entries = {"pts"};
        listed = packets_listed_here(file, {}, listing, [&stop] { return stop && stop(); });
        if (!listed && stop && stop()) {
            return std::nullopt;
        }
    }
    if (!listed) {
        const std::vector<std::string> command =
            probe ? std::vector<std::string>{tool, "-v", "error", "-select_streams", std::string(video_stream),
                                             "-read_intervals", "%+#240", "-show_entries", "packet=pts", "-of",
                                             "csv=p=0", input_path(file)}
                  : std::vector<std::string>{tool, "-v", "error", "-nostdin", "-i", input_path(file), "-map",
                                             "0:" + std::string(video_stream), "-c", "copy", "-frames:v", "240", "-f",
                                             "framecrc", "-"};
        try {
            platform::ProcessOutput output = platform::run_program(command, std::chrono::seconds(20), {}, stop);
            if (output.timed_out || output.stopped || output.exit_code != 0) {
                return std::nullopt;
            }
            listed = std::move(output.standard_output);
        } catch (const platform::ProcessError&) {
            return std::nullopt;  // not started
        }
    }
    std::vector<long long> times;
    std::istringstream lines(*listed);
    for (std::string line; framecrc::next_line(lines, line);) {
        const std::optional<framecrc::Packet> packet = probe ? std::nullopt : framecrc::packet_of(line);
        if (!probe && !packet) {
            continue;
        }
        // (ffprobe's N/A, a raw stream's or a packet's without one, is no number)
        if (const std::optional<long long> time = framecrc::time_in(probe ? std::string_view(line) : packet->pts)) {
            times.push_back(*time);
        }
    }
    return times;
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
    const std::optional<std::vector<long long>> times = first_packet_times(packets_tool(ffprobe), file, stop);
    if (!times) {
        return false;  // no answer: asked again next time, not remembered as one
    }
    const bool repeats = times_repeat_beside_a_gap(*times);
    const std::lock_guard lock(repeats_mutex);
    repeats_known()[file] = {.repeats = repeats, .identity = std::move(identity)};
    return repeats;
}

bool times_repeat_beside_a_gap(std::vector<long long> times) {
    std::ranges::sort(times);
    const auto packets = times.size();
    times.erase(std::unique(times.begin(), times.end()), times.end());
    if (times.size() == packets || times.size() < 3) {
        return false;
    }
    std::vector<long long> gaps;
    for (std::size_t i = 1; i < times.size(); ++i) {
        gaps.push_back(times[i] - times[i - 1]);
    }
    const auto middle = gaps.begin() + static_cast<std::ptrdiff_t>(gaps.size() / 2);
    std::ranges::nth_element(gaps, middle);
    const long long usual = *middle;
    return usual > 0 && std::ranges::any_of(gaps, [usual](long long gap) { return 2 * gap >= 3 * usual; });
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
