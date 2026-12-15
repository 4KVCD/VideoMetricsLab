#include "vml/alignment_reader.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aligner.h"
#include "alignment_parts.h"
#include "small_reads.h"
#include "vml/alignment.h"
#include "vml/app_decoders.h"
#include "vml/cancel.h"
#include "vml/decode_errors.h"
#include "vml/decoder_choice.h"
#include "vml/decoding_trust.h"
#include "vml/frame_sync.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/range_seek.h"
#include "vml/range_seek_proof.h"
#include "vml/video.h"

namespace vml {

using namespace alignment_parts;

namespace {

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
    return platform::file_key(info.path) + "|" + (crop ? crop->as_filter() : std::string()) + "|" +
           small_luma_scaler + "|" + std::to_string(width) + "x" + std::to_string(height);
}

// Frames [first, end) of a kept read, or nothing: within it, or from it to the video's end it reached. As many as
// are `enough`, where that is asked.
std::optional<Fingerprints> kept_read(const std::string& key, long long first, long long end,
                                      const std::function<bool(const Fingerprints&)>& enough) {
    const std::lock_guard lock(kept_mutex);
    for (const KeptRead& kept : kept_reads()) {
        if (kept.key != key) {
            continue;
        }
        if (std::optional<Fingerprints> answer = cut_frames(kept.prints, first, end, enough)) {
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
        const std::optional<std::string> picked = pick_decode(capabilities, vendor, video);
        const long long smallest = picked == "videotoolbox" ? videotoolbox_read_pixels : gpu_read_pixels;
        // ProRes on the CPU: each picture stands alone, so a read decodes only those it asks for
        return picked && picked != vulkan_prores_hwaccel && pixels(video) > smallest ? picked : std::nullopt;
    };
    AlignmentDecoders decoders{decoder(reference), decoder(test)};
    // Both on the one decoder only where both are large: otherwise the video costlier in software keeps it
    if (decoders.reference && decoders.test && std::min(pixels(reference), pixels(test)) <= shared_decoder_pixels) {
        const auto cost = [&](const VideoInfo& video) { return std::pair(pixels(video), video.bit_rate); };
        (cost(test) > cost(reference) ? decoders.reference : decoders.test).reset();
    }
    return decoders;
}

namespace {

// The GPU's decoder found wrong while lining up: no later pair of this process uses it. A run's own distrust
// (distrust_gpu_decoding) is another: a run starts trusting, and makes itself again where it finds it wrong.
std::atomic<bool>& gpu_found_wrong() {
    static std::atomic<bool> found{false};
    return found;
}

// One video's reads for an alignment. Its decoder is the first of these that can: the GPU's where it was given one
// (`hwaccel`), the app's software decoder, FFmpeg. One that does not start is left for the next, one that fails as
// it decodes for FFmpeg, which reads a damaged file on (so such a file is read twice at most); for good, and the
// read made again. Asked from two threads (align_with's chains).
class VideoReads {
public:
    VideoReads(VideoToRead video, const std::optional<std::string>& hwaccel, bool whole_reads)
        : video_(std::move(video)), whole_reads_(whole_reads) {
        video_.info.with_film_grain = false;  // the pictures themselves are looked for
        if (!video_.info.scaled_to) {         // (whose size changes: FFmpeg's alone)
            const bool gpu = hwaccel && !gpu_found_wrong() && !gpu_decoding_distrusted();
            for (const std::optional<std::string>& one : {gpu ? decoder_here(hwaccel) : std::nullopt,
                                                          decoder_here(std::nullopt)}) {
                if (one && (decoders_.empty() || decoders_.back() != *one)) {
                    decoders_.push_back(*one);
                }
            }
        }
        const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(video_.info.codec_name));
        if (codec == nullptr || codec->ffmpeg_decodes) {
            decoders_.emplace_back(ffmpeg_decodes);
        }
    }

    std::vector<Fingerprints> read(const std::vector<FrameSpan>& spans, int width, int height,
                                   const std::function<bool(const Fingerprints&)>& enough,
                                   const std::function<void(double)>& progress, const CancelToken& cancel);

private:
    static constexpr const char* ffmpeg_decodes = "ffmpeg";

    std::vector<Fingerprints> read_runs(const std::vector<FrameRun>& runs, const std::optional<RangeSeek>& seek,
                                        const std::string& decoder, const ReadSize& size,
                                        const std::function<bool(const Fingerprints&)>& enough,
                                        const std::function<void(double)>& progress, const CancelToken& cancel);
    std::vector<Fingerprints> read_merged(const std::vector<FrameRun>& runs, const std::string& decoder,
                                          const ReadSize& size,
                                          const std::function<bool(const Fingerprints&)>& enough,
                                          const std::function<void(double)>& progress, const CancelToken& cancel);
    std::optional<RangeSeek> proved_seek(long long first, const std::string& decoder, const CancelToken& cancel);
    void decoder_failed(std::size_t tried, const std::exception& error);

    VideoToRead video_;
    const bool whole_reads_;
    std::vector<std::string> decoders_;  // in the order tried
    std::atomic<std::size_t> decoder_{0};
    std::atomic<bool> seeks_{true};  // until a stream's pictures were not those its file proves (SeekRefused)
};

// Where a run starting at frame `first` is read from: the seek the file proves to reach it, or none.
std::optional<RangeSeek> VideoReads::proved_seek(long long first, const std::string& decoder,
                                                 const CancelToken& cancel) {
    const VideoInfo& info = video_.info;
    if (!seeks_ || !range_may_seek(first, frame_rate(info))) {
        return std::nullopt;
    }
    if (decoder == ffmpeg_decodes) {
        return ffmpeg_range_seek(info, first, video_.ffmpeg, video_.ffprobe, cancel);
    }
    return small_luma_seek(info, {video_.crop, 64, 36, {}, false}, first, video_.ffmpeg, video_.ffprobe, cancel);
}

// Leaves the decoder `tried`, whose read failed with `error` (read, below), for the next to try; the caller rethrows
// where there is none.
void VideoReads::decoder_failed(std::size_t tried, const std::exception& error) {
    if (const auto* failed = dynamic_cast<const GpuDecodeFailedError*>(&error); failed && failed->gpu_decoder()) {
        gpu_found_wrong() = true;
    }
    // FFmpeg is the last where it is there at all
    const bool started = dynamic_cast<const GpuDecodeUnavailableError*>(&error) == nullptr;
    const std::size_t next = started ? decoders_.size() - 1 : tried + 1;
    std::size_t now = tried;
    decoder_.compare_exchange_strong(now, next);  // (the other chain may have left it already)
    logger.info("Alignment: " + platform::path_text(video_.info.path.filename()) + " is read again by the " +
                decoders_[next] + " decoder, as the " + decoders_[tried] + " one could not (" + error.what() + ")");
}

std::vector<Fingerprints> VideoReads::read_runs(const std::vector<FrameRun>& runs,
                                                const std::optional<RangeSeek>& seek, const std::string& decoder,
                                                const ReadSize& size,
                                                const std::function<bool(const Fingerprints&)>& enough,
                                                const std::function<void(double)>& progress,
                                                const CancelToken& cancel) {
    RunPrints prints(runs, size, enough, progress);
    const long long last = runs.back().end == to_the_end ? video_.info.estimated_frame_count() : runs.back().end;
    long long wanted = 0;
    for (const FrameRun& run : runs) {
        wanted += std::min(run.end, last) - run.first;
    }
    prints.decoding(!seek, seek ? wanted : last);
    bool ended = true;
    if (decoder == ffmpeg_decodes) {
        ended = read_by_ffmpeg(video_, runs, seek, size, prints, cancel);
    } else {
        read_by_the_app(video_, decoder, runs, seek.has_value(), size, prints, cancel);
    }
    return prints.take(ended && !prints.stopped());
}

// `runs` by one decoder: each from a seek where the file proves its pictures' numbers, as a ranged run reads; the
// others in one pass from the start.
std::vector<Fingerprints> VideoReads::read_merged(const std::vector<FrameRun>& runs, const std::string& decoder,
                                                  const ReadSize& size,
                                                  const std::function<bool(const Fingerprints&)>& enough,
                                                  const std::function<void(double)>& progress,
                                                  const CancelToken& cancel) {
    // One reading: the runs read from a seek to each (by FFmpeg, which is started for each, one alone), or those read
    // from the video's start.
    struct Pass {
        std::vector<std::size_t> runs;
        std::optional<RangeSeek> seek;
    };
    std::vector<Pass> passes;
    std::vector<std::size_t> from_start;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const std::optional<RangeSeek> seek = proved_seek(runs[i].first, decoder, cancel);
        if (!seek) {
            from_start.push_back(i);
        } else if (passes.empty() || decoder == ffmpeg_decodes) {
            passes.push_back({{i}, seek});
        } else {
            passes.back().runs.push_back(i);
        }
    }
    // Not decoded from the start to a run well into it, where such reads are turned off: refused
    // before any of it is read. A run in the first half minute is decoded either way (seek_is_worthwhile),
    // and so is one further in with seeks turned off after a run distrusted one: still a whole read.
    if (!whole_reads_ && std::ranges::any_of(from_start, [&](std::size_t i) {
            return runs[i].first > 0 && seek_is_worthwhile(runs[i].first, frame_rate(video_.info));
        })) {
        throw WholeReadNeeded(platform::path_text(video_.info.path.filename()) +
                              " can't be read from the middle, so lining it up means decoding it from its "
                              "start, and reading whole videos to line them up is turned off");
    }
    if (!from_start.empty()) {
        passes.push_back({from_start, std::nullopt});
    }
    std::vector<Fingerprints> read(runs.size());
    double done = 0;
    for (const Pass& pass : passes) {
        std::vector<FrameRun> together;
        for (const std::size_t i : pass.runs) {
            together.push_back(runs[i]);
        }
        std::vector<Fingerprints> got = read_runs(together, pass.seek, decoder, size, enough, [&](double share) {
            if (progress) {
                progress((done + share) / static_cast<double>(passes.size()));
            }
        }, cancel);
        for (std::size_t k = 0; k < pass.runs.size(); ++k) {
            read[pass.runs[k]] = std::move(got[k]);
        }
        ++done;
    }
    return read;
}

std::vector<Fingerprints> VideoReads::read(const std::vector<FrameSpan>& spans, int width, int height,
                                           const std::function<bool(const Fingerprints&)>& enough,
                                           const std::function<void(double)>& progress, const CancelToken& cancel) {
    const VideoInfo& info = video_.info;
    if (info.is_raw_stream()) {
        throw std::runtime_error("a raw stream's frames cannot be lined up by content");
    }
    if (decoders_.empty()) {
        throw std::runtime_error(platform::path_text(info.path.filename()) + ": " +
                                 unfed_failure(info, FilmGrainRefusal(feed_refusal(info).value_or("no decoder"))).value());
    }
    // The runs asked for, put together where they meet or overlap.
    std::vector<FrameRun> asked;
    for (const FrameSpan& span : spans) {
        const long long first = std::max(0LL, span.first);
        asked.push_back({first, span.max_frames >= to_the_end - first ? to_the_end : first + span.max_frames});
    }
    // `enough` stops a read of one span alone
    const std::function<bool(const Fingerprints&)> enough_of_one = spans.size() == 1 ? enough : nullptr;
    // Read before, every span: cut from what was kept.
    const std::string key = read_key(info, video_.crop, width, height);
    std::vector<Fingerprints> kept;
    for (const FrameRun& want : asked) {
        std::optional<Fingerprints> one = kept_read(key, want.first, want.end, enough_of_one);
        if (!one) {
            break;
        }
        kept.push_back(std::move(*one));
    }
    if (kept.size() == asked.size()) {
        if (progress) {
            progress(1.0);
        }
        return kept;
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
    std::vector<Fingerprints> read;
    double furthest = 0;  // a read made again does not take its progress back
    const std::function<void(double)> onward = [&](double share) {
        furthest = std::max(furthest, share);
        if (progress) {
            progress(furthest);
        }
    };
    while (true) {
        const std::size_t tried = decoder_;
        try {
            read = read_merged(runs, decoders_[tried], read_size(width, height), enough_of_one, onward,
                               cancel);
            break;
        } catch (const Cancelled&) {
            throw;
        } catch (const WholeReadNeeded&) {
            throw;
        } catch (const SeekRefused& error) {
            cancel.throw_if_cancelled();
            seeks_ = false;
            logger.info("Alignment: " + platform::path_text(info.path.filename()) + " is read without seeks (" +
                        error.what() + ")");
        } catch (const std::exception& error) {
            cancel.throw_if_cancelled();
            if (tried + 1 >= decoders_.size()) {
                throw;
            }
            decoder_failed(tried, error);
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
}

}  // namespace

FingerprintSpansReader video_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                          const VideoInfo& reference, const VideoInfo& test,
                                          const std::optional<CropBox>& reference_crop,
                                          const std::optional<CropBox>& test_crop, bool whole_reads,
                                          const AlignmentDecoders& decoders) {
    // Shared by the reader's copies, which align_with calls from two threads.
    const auto of_reference = std::make_shared<VideoReads>(VideoToRead{ffmpeg, ffprobe, reference, reference_crop},
                                                           decoders.reference, whole_reads);
    const auto of_test =
        std::make_shared<VideoReads>(VideoToRead{ffmpeg, ffprobe, test, test_crop}, decoders.test, whole_reads);
    return [=](AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
               const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress,
               const CancelToken& cancel) {
        return (side == AlignSide::reference ? of_reference : of_test)
            ->read(spans, width, height, enough, progress, cancel);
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
    return align_with(video_fingerprints(ffmpeg, ffprobe, reference, test, reference_crop, test_crop, whole_reads,
                                          decoders),
                      fps,
                      reference.estimated_frame_count(), test.estimated_frame_count(), width, height, reading, cancel,
                      say, progress, center);
}

}  // namespace vml
