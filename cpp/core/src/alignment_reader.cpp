#include "vml/alignment_reader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "aligner.h"
#include "alignment_parts.h"
#include "vml/alignment.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
#include "vml/hardware_decoding.h"
#include "vml/platform/paths.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"
#include "vml/range_seek.h"
#include "vml/range_seek_proof.h"
#include "vml/video.h"

namespace vml {

using namespace alignment_parts;

namespace {

constexpr long long to_the_end = std::numeric_limits<long long>::max();

// [first, end) of a run of frames; `end` to_the_end: to the video's end.
struct FrameRun {
    long long first = 0;
    long long end = to_the_end;
    long long length() const { return end == to_the_end ? to_the_end : end - first; }
};

// A read on the GPU that FFmpeg ended with an error, or with no frame: read again in software.
class GpuReadFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// One FFmpeg process handing over the frames of `runs` (in order, apart) of `info`, as Fingerprints each:
// from `seek` (one run alone, proved: its pictures kept by their timestamps), else from the start, the frames
// between the runs dropped by number. A process that ends with an error has not reached the video's end.
// With `hwaccel`, decoded on the GPU, its frames downloaded, then cut and scaled on the CPU as in software:
// an error or no frame at all throws GpuReadFailed instead, whatever was read.
std::vector<Fingerprints> read_runs(const std::string& ffmpeg, const VideoInfo& info,
                                    const std::optional<CropBox>& crop, const std::vector<FrameRun>& runs,
                                    const std::optional<RangeSeek>& seek, const std::optional<std::string>& hwaccel,
                                    int width, int height, const std::function<bool(const Fingerprints&)>& enough,
                                    const std::function<void(double)>& progress, const CancelToken& cancel) {
    // The GPU's surfaces downloaded in their own format, before any filter that works on the picture.
    std::string filters = hwaccel ? "hwdownload,format=" + hw_native_format(info.pix_fmt) + "," : "";
    long long wanted = 0;  // the frames handed over, to_the_end where a run is
    for (const FrameRun& run : runs) {
        wanted = run.end == to_the_end || wanted == to_the_end ? to_the_end : wanted + run.length();
    }
    if (seek) {
        FrameRange range;
        range.start = range.decode_start = runs.front().first;
        filters += *range_trim_filter(range, seek) + ",";
    } else if (runs.size() > 1 || runs.front().first > 0) {
        std::string select;
        for (const FrameRun& run : runs) {
            select += (select.empty() ? "" : "+") +
                      (run.end == to_the_end ? "gte(n\\," + std::to_string(run.first) + ")"
                                             : "between(n\\," + std::to_string(run.first) + "\\," +
                                                   std::to_string(run.end - 1) + ")");
        }
        filters += "select='" + select + "',";
    }
    if (crop && !crop->is_noop(info.width, info.height)) {
        filters += crop->as_filter() + ",";
    }
    filters += "scale=" + std::to_string(width) + ":" + std::to_string(height) + ":flags=area,format=gray";
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-loglevel", "error"});
    const std::vector<std::string> gpu = hwaccel_args(hwaccel);
    command.insert(command.end(), gpu.begin(), gpu.end());
    const std::vector<std::string> input = with_seek({as_stored}, seek);
    command.insert(command.end(), input.begin(), input.end());
    command.insert(command.end(), {"-i", input_path(info.path), "-map", "0:" + std::string(video_stream), "-an",
                                   "-sn", "-dn", "-vf", filters});
    if (wanted != to_the_end) {
        command.insert(command.end(), {"-frames:v", std::to_string(wanted)});
    }
    // Every decoded picture once: FFmpeg would otherwise fill gaps in the timestamps with copies.
    command.insert(command.end(), {"-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"});
    logger.info("Alignment (" + std::string(seek ? "from a proved seek" : "from the start") +
                "): " + python_list2cmdline(command));
    std::vector<Fingerprints> got(runs.size());
    for (std::size_t i = 0; i < runs.size(); ++i) {
        got[i].width = width;
        got[i].height = height;
        got[i].first = runs[i].first;
    }
    // What the process decodes, for its progress: from the start up to the last run's end.
    const long long last = runs.back().end == to_the_end ? info.estimated_frame_count() : runs.back().end;
    const long long total = std::max(1LL, seek ? (wanted == to_the_end ? last - runs.front().first : wanted) : last);
    const auto frame_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    platform::ChildProcess process = platform::ChildProcess::start(command);
    bool stopped = false;
    std::size_t at = 0;  // the run being filled
    long long handed = 0;
    {
        const CancelToken::Attached attached = cancel.attach(process);
        std::vector<std::uint8_t> frame(frame_bytes);
        long long told = 0;
        while (at < runs.size()) {
            if (got[at].count() >= runs[at].length()) {
                ++at;
                continue;
            }
            if (process.read_full(frame.data(), frame_bytes) < frame_bytes) {
                break;
            }
            got[at].luma.insert(got[at].luma.end(), frame.begin(), frame.end());
            ++handed;
            if (enough && runs.size() == 1 && enough(got[at])) {
                stopped = true;
                process.terminate();
                break;
            }
            if (progress && handed - told >= 24) {
                told = handed;
                // From the start, the frames before each run are decoded too: the share is of the frames up
                // to the one just handed over.
                const long long done = seek ? handed : got[at].end();
                progress(std::min(1.0, static_cast<double>(done) / static_cast<double>(total)));
            }
        }
        const int code = stopped ? (process.wait_untold(), 0) : process.wait();
        cancel.throw_if_cancelled();
        // Before the partial read is taken: what a failing GPU decoder gave is not trusted.
        if (hwaccel && (code != 0 || handed == 0)) {
            const std::string error = repeatable_ffmpeg_text(python_strip(process.standard_error()));
            throw GpuReadFailed(code == 0        ? std::string("no frame decoded")
                                : error.empty() ? "FFmpeg exited with code " + platform::exit_code_text(code)
                                                : error);
        }
        if (code != 0 && handed == 0) {
            throw std::runtime_error("FFmpeg could not decode " + platform::path_text(info.path.filename()) + ": " +
                                     repeatable_ffmpeg_text(python_strip(process.standard_error())));
        }
        if (code != 0) {
            // Ended by an error partway: what was read stands, but it is not the video's end.
            logger.warning("Alignment: FFmpeg ended with an error after " + std::to_string(handed) +
                           " frames of " + platform::path_text(info.path.filename()) + ": " +
                           std::string(python_strip(process.standard_error())));
            return got;
        }
    }
    if (!stopped) {
        for (std::size_t i = 0; i < runs.size(); ++i) {
            got[i].reached_end = got[i].count() < runs[i].length();
        }
    }
    return got;
}

// The reads of this process, kept for the next check (the window checks one pair at a time): test videos cut
// from one place in one reference read the same frames of it, and a reference that can't be sought is
// decoded from its start for each. Kept by the file as it is (its size and time), the black bars it is cut
// by and the size read; a read wholly within one kept is cut from it. At most cache_limit bytes, the oldest
// let go first.
struct KeptRead {
    std::string key;
    Fingerprints prints;
};
std::mutex kept_mutex;
std::deque<KeptRead>& kept_reads() {
    static std::deque<KeptRead> reads;
    return reads;
}
constexpr std::size_t cache_limit = 300ULL * 1024 * 1024;

std::string read_key(const VideoInfo& info, const std::optional<CropBox>& crop, int width, int height) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(info.path, error);
    // long long: libc++'s file-time count is __int128, which std::to_string has no overload for (MSVC's is
    // already long long, so Windows keys are unchanged).
    const auto time =
        static_cast<long long>(std::filesystem::last_write_time(info.path, error).time_since_epoch().count());
    return platform::path_text(info.path) + "|" + std::to_string(error ? 0 : bytes) + "|" + std::to_string(time) +
           "|" + (crop ? crop->as_filter() : std::string()) + "|" + std::to_string(width) + "x" +
           std::to_string(height);
}

// Frames [first, end) of a kept read, or nothing: within it, or from it to the video's end it reached.
std::optional<Fingerprints> kept_read(const std::string& key, long long first, long long end) {
    const std::lock_guard lock(kept_mutex);
    for (const KeptRead& kept : kept_reads()) {
        if (kept.key != key) {
            continue;
        }
        if (std::optional<Fingerprints> answer = cut_frames(kept.prints, first, end)) {
            return answer;
        }
    }
    return std::nullopt;
}

void keep_read(const std::string& key, const Fingerprints& prints) {
    if (prints.count() == 0 || prints.luma.size() > cache_limit) {
        return;
    }
    const std::lock_guard lock(kept_mutex);
    std::deque<KeptRead>& reads = kept_reads();
    reads.push_front({key, prints});
    std::size_t total = 0;
    for (auto at = reads.begin(); at != reads.end(); ++at) {
        total += at->prints.luma.size();
        if (total > cache_limit) {
            reads.erase(at, reads.end());
            break;
        }
    }
}

}  // namespace

AlignmentDecoders alignment_decoders(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                     const VideoInfo& reference, const VideoInfo& test) {
    const auto pixels = [](const VideoInfo& video) { return video.width * static_cast<long long>(video.height); };
    const auto decoder = [&](const VideoInfo& video) -> std::optional<std::string> {
        if (video.scaled_to) {
            return std::nullopt;
        }
        const std::optional<std::string> picked = seek_safe_decoder(pick_decode(capabilities, vendor, video), video);
        const long long smallest = picked == "videotoolbox"                     ? videotoolbox_read_pixels
                                   : picked == "cuda" || picked == "d3d11va" ? gpu_read_pixels
                                                                             : -1;
        return smallest >= 0 && pixels(video) > smallest ? picked : std::nullopt;
    };
    AlignmentDecoders decoders{decoder(reference), decoder(test)};
    // Both on the one decoder only where both are large: otherwise the video costlier in software keeps it
    if (decoders.reference && decoders.test && std::min(pixels(reference), pixels(test)) <= shared_decoder_pixels) {
        const auto cost = [&](const VideoInfo& video) { return std::pair(pixels(video), video.bit_rate); };
        (cost(test) > cost(reference) ? decoders.reference : decoders.test).reset();
    }
    return decoders;
}

FingerprintSpansReader ffmpeg_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                           const VideoInfo& reference, const VideoInfo& test,
                                           const std::optional<CropBox>& reference_crop,
                                           const std::optional<CropBox>& test_crop, bool whole_reads,
                                           const AlignmentDecoders& decoders) {
    // Set once a video's GPU read has failed (reference, test): its later reads go to software. Shared by the
    // reader's copies, which align_with calls from two threads.
    const auto gpu_failures = std::make_shared<std::array<std::atomic<bool>, 2>>();
    return [=](AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
               const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress,
               const CancelToken& cancel) {
        const VideoInfo& info = side == AlignSide::reference ? reference : test;
        const std::optional<CropBox>& crop = side == AlignSide::reference ? reference_crop : test_crop;
        if (info.is_raw_stream()) {
            throw std::runtime_error("a raw stream's frames cannot be lined up by content");
        }
        // The runs asked for, put together where they meet or overlap.
        std::vector<FrameRun> asked;
        for (const FrameSpan& span : spans) {
            const long long first = std::max(0LL, span.first);
            asked.push_back({first, span.max_frames >= to_the_end - first ? to_the_end : first + span.max_frames});
        }
        // Read before, every span: cut from what was kept (not with `enough`, which stops a read early).
        const std::string key = read_key(info, crop, width, height);
        if (!enough) {
            std::vector<Fingerprints> answers;
            for (const FrameRun& want : asked) {
                std::optional<Fingerprints> kept = kept_read(key, want.first, want.end);
                if (!kept) {
                    break;
                }
                answers.push_back(std::move(*kept));
            }
            if (answers.size() == asked.size()) {
                if (progress) {
                    progress(1.0);
                }
                return answers;
            }
        }
        std::vector<FrameRun> merged = asked;
        std::ranges::sort(merged, {}, &FrameRun::first);
        std::vector<FrameRun> runs;
        for (const FrameRun& run : merged) {
            if (!runs.empty() && run.first <= runs.back().end) {
                runs.back().end = std::max(runs.back().end, run.end);
            } else {
                runs.push_back(run);
            }
        }
        // Each run read from a seek where the file proves its pictures' numbers, as a ranged run reads;
        // the others in one pass from the start.
        std::vector<Fingerprints> read(runs.size());
        std::vector<std::size_t> from_start;
        std::vector<std::pair<std::size_t, RangeSeek>> sought;
        for (std::size_t i = 0; i < runs.size(); ++i) {
            std::optional<RangeSeek> seek =
                runs[i].first > 0 ? ffmpeg_range_seek(info, runs[i].first, ffmpeg, ffprobe, cancel) : std::nullopt;
            if (seek) {
                sought.emplace_back(i, *seek);
            } else {
                from_start.push_back(i);
            }
        }
        // Not decoded from the start to a run well into it, where such reads are turned off: refused
        // before any of it is read. A run in the first half minute is decoded either way (seek_is_worthwhile),
        // and so is one further in with seeks turned off after a run distrusted one: still a whole read.
        if (!whole_reads && std::ranges::any_of(from_start, [&runs, &info](std::size_t i) {
                return runs[i].first > 0 && seek_is_worthwhile(runs[i].first, frame_rate(info));
            })) {
            throw WholeReadNeeded(platform::path_text(info.path.filename()) +
                                  " can't be read from the middle, so lining it up means decoding it from its "
                                  "start, and reading whole videos to line them up is turned off");
        }
        const double passes = static_cast<double>(sought.size() + (from_start.empty() ? 0 : 1));
        double pass = 0;
        const auto part = [&](double share) {
            if (progress) {
                progress((pass + share) / passes);
            }
        };
        const std::optional<std::string>& decoder =
            side == AlignSide::reference ? decoders.reference : decoders.test;
        std::atomic<bool>& gpu_failed = (*gpu_failures)[side == AlignSide::reference ? 0 : 1];
        // One read, on the video's GPU decoder where it has one, again in software where the GPU fails it.
        const auto read_with = [&](const std::vector<FrameRun>& these, const std::optional<RangeSeek>& seek) {
            const auto read_by = [&](const std::optional<std::string>& hwaccel) {
                return read_runs(ffmpeg, info, crop, these, seek, hwaccel, width, height,
                                 spans.size() == 1 ? enough : nullptr, part, cancel);
            };
            if (!decoder || gpu_failed) {
                return read_by(std::nullopt);
            }
            try {
                return read_by(decoder);
            } catch (const GpuReadFailed& error) {
                gpu_failed = true;
                logger.info("Alignment: " + *decoder + " could not decode " +
                            platform::path_text(info.path.filename()) + " (" + error.what() +
                            "); its reads are decoded in software");
                return read_by(std::nullopt);
            }
        };
        for (const auto& [i, seek] : sought) {
            read[i] = read_with({runs[i]}, seek).front();
            ++pass;
        }
        if (!from_start.empty()) {
            std::vector<FrameRun> together;
            for (const std::size_t i : from_start) {
                together.push_back(runs[i]);
            }
            std::vector<Fingerprints> got = read_with(together, std::nullopt);
            for (std::size_t k = 0; k < from_start.size(); ++k) {
                read[from_start[k]] = std::move(got[k]);
            }
        }
        // Kept for the next check: whole reads only (not cut short by `enough`).
        if (!enough) {
            for (const Fingerprints& whole : read) {
                keep_read(key, whole);
            }
        }
        // Each span asked for, cut from the run that holds it.
        std::vector<Fingerprints> answers;
        const auto bytes = static_cast<long long>(width) * height;
        for (const FrameRun& want : asked) {
            Fingerprints answer;
            answer.width = width;
            answer.height = height;
            answer.first = want.first;
            for (std::size_t i = 0; i < runs.size(); ++i) {
                if (want.first < runs[i].first || want.first >= runs[i].end) {
                    continue;
                }
                const Fingerprints& whole = read[i];
                const long long from = std::min(want.first, whole.end());
                const long long to = std::min(want.end, whole.end());
                answer.luma.assign(whole.luma.begin() + (from - whole.first) * bytes,
                                   whole.luma.begin() + (to - whole.first) * bytes);
                answer.reached_end = whole.reached_end && want.end > whole.end();
                break;
            }
            answers.push_back(std::move(answer));
        }
        return answers;
    };
}

Alignment align_pair(const std::string& ffmpeg, const std::string& ffprobe, const VideoInfo& reference,
                     const VideoInfo& test, const std::optional<CropBox>& reference_crop,
                     const std::optional<CropBox>& test_crop, const AlignmentOptions& options,
                     const CancelToken& cancel, bool whole_reads, const std::function<void(const std::string&)>& say,
                     const std::function<void(double)>& progress, long long center,
                     const AlignmentDecoders& decoders) {
    const double fps = reference.fps > 0 ? reference.fps : test.fps;
    if (fps <= 0) {
        throw std::runtime_error("the videos' frame rate is not known");
    }
    // The confirming PSNR at the test's picture shape, at most confirm_width wide.
    int width = test_crop ? test_crop->w : test.frame_size().first;
    int height = test_crop ? test_crop->h : test.frame_size().second;
    if (width > options.confirm_width) {
        height = static_cast<int>(std::lround(static_cast<double>(height) * options.confirm_width / width));
        width = options.confirm_width;
    }
    width = std::max(16, width / 2 * 2);
    height = std::max(16, height / 2 * 2);
    // With whole reads turned off, a short video's windows are read one by one as well.
    AlignmentOptions reading = options;
    if (!whole_reads) {
        reading.whole_read_seconds = 0;
    }
    return align_with(ffmpeg_fingerprints(ffmpeg, ffprobe, reference, test, reference_crop, test_crop, whole_reads,
                                          decoders),
                      fps,
                      reference.estimated_frame_count(), test.estimated_frame_count(), width, height, reading, cancel,
                      say, progress, center);
}

}  // namespace vml
