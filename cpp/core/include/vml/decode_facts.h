// What the app learns of a file's decoding and keeps for the process: whether its
// packets repeat timestamps, and the pairs its own decoders refused.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace vml {

// A pair whose packets repeat timestamps (a file cut by a stream copy that left them broken): the app's own
// decoders can't match their pictures to them and fail where they meet one, after whatever came before
// (a whole film's start, where the other video can't be sought: DecodeFailure::timestamps_repeat). Once one
// has, the pair's later passes in
// this process decode through FFmpeg at once; a pass in a process of its own is told (Vship's request).
// Not the GPU's fault: its decoding stays trusted. These answers, and the ones below, hold for the files as
// they were (file_identity): a file replaced under the same name since is asked again.
void note_app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted);
bool app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted);
// Whether a video's first packets repeat a timestamp (ffprobe, once per file in this process): the usual
// mark of such a cut, seen before a decoder of the app's is opened on it (and before the other video is
// decoded up to the range). False also where there is no answer: ffprobe can't say, or `stop` ended the read
// (timestamps_repeat_known then still knows nothing, and the next call asks again).
// `ffprobe` may be FFmpeg instead (its framecrc of a stream copy), where only it is at hand. `stop`: where
// given, asked as it reads; true ends the read.
bool timestamps_repeat_early(const std::string& ffprobe, const std::filesystem::path& file,
                             const std::function<bool()>& stop = nullptr);
// The same of a pair, asked of the source first: whether FFmpeg is to decode it at once, as after a decoder of the
// app's failed on it.
bool packets_repeat_timestamps(const std::string& ffprobe, const std::filesystem::path& source,
                               const std::filesystem::path& distorted);
// Its answer where it was given already, without asking ffprobe (the window's thread; it reads the file's
// size and time): nothing where it wasn't.
std::optional<bool> timestamps_repeat_known(const std::filesystem::path& file);
// Notes the answer for `file`, given by the process that started this one (a pass's request), so that
// timestamps_repeat_early does not ask ffprobe again here.
void note_timestamps_repeat(const std::filesystem::path& file, bool repeats);
// timestamps_repeat_early's rule, on the presentation times of a file's first packets in any order: a time repeated
// where a frame's time is missing beside it, two pictures put on one time and the next time left empty, as a broken
// stream copy leaves them. Not two fields of a picture coded apart, which share a time with none missing, nor a
// variable frame rate, which repeats none.
bool times_repeat_beside_a_gap(std::vector<long long> times);

}  // namespace vml
