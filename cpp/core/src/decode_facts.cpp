// Process-local cache of decoding facts (decode_facts.h): repeating packet
// timestamps and pairs where in-app decoding was refused. Entries are keyed
// with file_identity() so replaced files are re-checked.

#include "vml/decode_facts.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <set>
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
#include "vml/video.h"

namespace vml {

namespace {

using Pair = std::pair<std::filesystem::path, std::filesystem::path>;

// Refused (source, distorted) pairs paired with their file identities at refusal time.
std::mutex refused_mutex;
std::map<Pair, std::pair<std::string, std::string>>& refused_pairs() {
    static std::map<Pair, std::pair<std::string, std::string>> pairs;
    return pairs;
}

// Cached repeating-timestamp verdict paired with the file identity when checked.
struct RepeatsVerdict {
    bool repeats = false;
    std::string identity;
};
std::mutex repeats_mutex;
std::condition_variable probe_finished;
// One reader per file revision. A failed or cancelled owner releases the
// slot without a verdict so a waiting caller can try its own probe.
struct PacketProbe {
    using Key = std::pair<std::filesystem::path, std::string>;
    Key key;
    bool owned = false;
    static inline std::set<Key> pending;

    ~PacketProbe() {
        if (!owned) return;
        {
            const std::lock_guard lock(repeats_mutex);
            pending.erase(key);
        }
        probe_finished.notify_all();
    }
};
std::map<std::filesystem::path, RepeatsVerdict>& repeats_known() {
    static std::map<std::filesystem::path, RepeatsVerdict> known;
    return known;
}

// Looks up a cached verdict under repeats_mutex, evicting it if the file's
// identity changed. Caller computes `identity` outside the lock to avoid
// blocking the UI thread on slow network-share stat() calls.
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

// Returns true if the stem of `tool` contains `name` (case-insensitive).
bool is_program(const std::string& tool, std::string_view name) {
    return ascii_lower(platform::path_text(platform::path_from_text(tool).stem())).find(name) != std::string::npos;
}

// Resolves ffprobe from `tool` (checking beside ffmpeg if ffmpeg was passed),
// falling back to `tool` itself when ffprobe isn't found.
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

// Reads PTS values for the first 240 video packets via in-process packet
// listing, ffprobe, or ffmpeg framecrc. Returns nullopt on error or stop.
std::optional<std::vector<long long>> first_packet_times(const std::string& tool, const std::filesystem::path& file,
                                                         const std::function<bool()>& stop) {
    const bool probe = is_program(tool, "ffprobe");
    // Prefer in-process packet listing when ffprobe is requested.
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
            return std::nullopt;  // failed to launch
        }
    }
    std::vector<long long> times;
    std::istringstream lines(*listed);
    for (std::string line; framecrc::next_line(lines, line);) {
        const std::optional<framecrc::Packet> packet = probe ? std::nullopt : framecrc::packet_of(line);
        if (!probe && !packet) {
            continue;
        }
        // Skip non-numeric PTS entries such as ffprobe's "N/A".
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
            return std::nullopt;  // avoid stat() for uncached paths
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
    // Snapshot identity before reading packets so concurrent replacement invalidates the cache.
    PacketProbe probe{{file, file_identity(file)}};
    auto& identity = probe.key.second;
    for (;;) {
        if (stop && stop()) return false;
        std::unique_lock lock(repeats_mutex);
        if (const auto known = repeats_now(file, identity)) return *known;
        if (PacketProbe::pending.insert(probe.key).second) {
            probe.owned = true;
            break;
        }
        const auto ready = [&] { return !PacketProbe::pending.contains(probe.key); };
        if (stop) {
            if (!probe_finished.wait_for(lock, std::chrono::milliseconds(25), ready)) continue;
        } else {
            probe_finished.wait(lock, ready);
        }
        lock.unlock();
        // A replacement may have arrived while this caller waited.
        identity = file_identity(file);
    }
    // Skip spawning a subprocess for missing files (~15 ms wasted per call).
    if (std::error_code missing; !std::filesystem::exists(file, missing)) {
        return false;
    }
    const std::optional<std::vector<long long>> times = first_packet_times(packets_tool(ffprobe), file, stop);
    if (!times) {
        return false;  // probe failed: don't cache so future calls can retry
    }
    if ((stop && stop()) || file_identity(file) != identity) return false;
    const bool repeats = times_repeat_beside_a_gap(*times);
    const std::lock_guard lock(repeats_mutex);
    repeats_known()[file] = {.repeats = repeats, .identity = identity};
    return repeats;
}

bool times_repeat_beside_a_gap(std::vector<long long> times) {
    std::ranges::sort(times);
    const auto packets = times.size();
    times.erase(std::unique(times.begin(), times.end()), times.end());
    if (times.size() == packets || times.size() < 3) {
        return false;
    }
    std::vector<unsigned long long> gaps;
    for (std::size_t i = 1; i < times.size(); ++i) {
        gaps.push_back(static_cast<unsigned long long>(times[i]) - static_cast<unsigned long long>(times[i - 1]));
    }
    const auto middle = gaps.begin() + static_cast<std::ptrdiff_t>(gaps.size() / 2);
    std::ranges::nth_element(gaps, middle);
    const unsigned long long usual = *middle;
    // Distinct sorted timestamps have a positive gap, possibly wider than signed 64 bits.
    return std::ranges::any_of(gaps, [usual](auto gap) {
        return gap >= usual && gap - usual >= usual / 2 + usual % 2;
    });
}

bool packets_repeat_timestamps(const std::string& ffprobe, const VideoInfo& source, const VideoInfo& distorted) {
    return (!source.timed_raw && timestamps_repeat_early(ffprobe, source.path)) ||
           (!distorted.timed_raw && timestamps_repeat_early(ffprobe, distorted.path));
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
            return false;  // fast path: avoid stat() for pairs never refused
        }
    }
    // Compute file identities outside the lock, then verify/evict under one hold.
    const std::pair identities{file_identity(source), file_identity(distorted)};
    const std::lock_guard lock(refused_mutex);
    std::map<Pair, std::pair<std::string, std::string>>& pairs = refused_pairs();
    const auto found = pairs.find({source, distorted});
    if (found == pairs.end()) {
        return false;
    }
    if (found->second != identities) {
        pairs.erase(found);  // file replaced; allow retrying in-app decoding
        return false;
    }
    return true;
}

}  // namespace vml
