// Process-wide cache of per-file decoding facts: whether a file's packets have
// repeated timestamps, and which pairs have been marked to bypass in-app decoding.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace vml {

// Marks a source/distorted pair to bypass in-app decoding for subsequent passes
// (e.g., after DecodeFailure::timestamps_repeat on a broken stream-copied cut).
// Does not distrust the GPU. All cached facts are keyed by file_identity so
// replaced files are re-checked automatically.
void note_app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted);
bool app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted);

// Probes the file's initial packets via ffprobe (cached once per process) for
// repeated timestamps, allowing a broken cut to bypass in-app decoding upfront.
// Returns false on probe failure or early cancellation via `stop` (in which
// case the result is not cached). `ffprobe` may also be an FFmpeg executable
// (using stream-copy framecrc).
bool timestamps_repeat_early(const std::string& ffprobe, const std::filesystem::path& file,
                             const std::function<bool()>& stop = nullptr);

// Checks both videos of a pair (source first) via timestamps_repeat_early().
bool packets_repeat_timestamps(const std::string& ffprobe, const std::filesystem::path& source,
                               const std::filesystem::path& distorted);

// Returns the cached timestamps_repeat_early() result without invoking ffprobe
// (safe for the UI thread; stats the file to verify identity), or std::nullopt.
std::optional<bool> timestamps_repeat_known(const std::filesystem::path& file);

// Seeds the process cache with a result passed from a parent process so child
// processes skip re-probing with ffprobe.
void note_timestamps_repeat(const std::filesystem::path& file, bool repeats);

// Core heuristic for timestamps_repeat_early(): detects a repeated presentation
// timestamp adjacent to a missing frame slot (characteristic of broken stream
// copies), while ignoring paired interlaced fields (no gap) and VFR (no repeats).
bool times_repeat_beside_a_gap(std::vector<long long> times);

}  // namespace vml
