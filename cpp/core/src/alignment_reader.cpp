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

// Process-wide LRU cache of decoded fingerprint reads (up to 300 MB) keyed by
// file stamp, crop, scaler, and dimensions so multiple test videos sharing a
// reference reuse its decoded spans (especially unseekable references).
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

// Returns frames [first, end) from the cache if a cached read covers them, else nullopt.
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
    const auto decoder = [&](const VideoInfo& video) -> std::optional<std::string> {
        if (video.scaled_to) {
            return std::nullopt;
        }
        const std::optional<std::string> picked = pick_decode(capabilities, vendor, video);
        // ProRes is intra-only, so CPU decode only decodes requested frames.
        if (!picked || picked == vulkan_prores_hwaccel) {
            return std::nullopt;
        }
        const long long pixels = video.width * static_cast<long long>(video.height);
        const bool large_enough = picked == "qsv" ? pixels > gpu_read_pixels : pixels >= gpu_read_pixels;
        return large_enough || picked == "videotoolbox" ? picked : std::nullopt;
    };
    return {decoder(reference), decoder(test)};
}

namespace {

// Sticky flag disabling GPU decode for subsequent alignments in this process
// after a GPU decoder error (separate from per-run distrust_gpu_decoding()).
std::atomic<bool>& gpu_found_wrong() {
    static std::atomic<bool> found{false};
    return found;
}

// Thread-safe reader for one video during alignment. Tries decoders in order
// (GPU -> built-in CPU -> FFmpeg), falling back permanently on failure (to
// FFmpeg if decoding already started, since FFmpeg tolerates damaged files).
class VideoReads {
public:
    VideoReads(VideoToRead video, const std::optional<std::string>& hwaccel, bool whole_reads)
        : video_(std::move(video)), whole_reads_(whole_reads) {
        video_.info.with_film_grain = false;  // align underlying pictures without synthetic grain
        if (!video_.info.scaled_to) {         // mid-stream size changes require FFmpeg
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
    std::vector<Fingerprints> read_merged(std::vector<FrameRun>& runs, const std::string& decoder,
                                          const ReadSize& size, const FrameSpan& tail,
                                          const std::function<bool(const Fingerprints&)>& enough,
                                          const std::function<void(double)>& progress, const CancelToken& cancel);
    std::optional<RangeSeek> proved_seek(long long first, const std::string& decoder, const CancelToken& cancel);
    void decoder_failed(std::size_t tried, const std::exception& error);

    VideoToRead video_;
    const bool whole_reads_;
    std::vector<std::string> decoders_;  // fallback order
    std::atomic<std::size_t> decoder_{0};
    std::atomic<bool> seeks_{true};  // cleared if SeekRefused proves container seeks unreliable
};

// Returns a verified keyframe seek for frame `first`, or nullopt if seeking is disabled/unproven.
std::optional<RangeSeek> VideoReads::proved_seek(long long first, const std::string& decoder,
                                                 const CancelToken& cancel) {
    const VideoInfo& info = video_.info;
    if (info.is_raw_stream() || !seeks_ || !range_may_seek(first, frame_rate(info))) {
        return std::nullopt;
    }
    if (decoder == ffmpeg_decodes) {
        return ffmpeg_range_seek(info, first, video_.ffmpeg, video_.ffprobe, cancel);
    }
    return small_luma_seek(info, {video_.crop, 64, 36, {}, false}, first, video_.ffmpeg, video_.ffprobe, cancel);
}

// Advances `decoder_` past `tried` after `error` (jumping straight to FFmpeg if decoding had already started).
void VideoReads::decoder_failed(std::size_t tried, const std::exception& error) {
    if (const auto* failed = dynamic_cast<const GpuDecodeFailedError*>(&error); failed && failed->gpu_decoder()) {
        gpu_found_wrong() = true;
    }
    // FFmpeg is always last in `decoders_` when available.
    const bool started = dynamic_cast<const GpuDecodeUnavailableError*>(&error) == nullptr;
    const std::size_t next = started ? decoders_.size() - 1 : tried + 1;
    std::size_t now = tried;
    decoder_.compare_exchange_strong(now, next);  // another thread may have already advanced it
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

std::vector<FrameRun> merged_runs(std::vector<FrameRun> merged) {
    std::ranges::sort(merged, {}, &FrameRun::first);
    std::vector<FrameRun> runs;
    for (const FrameRun& run : merged) {
        if (!runs.empty() && run.first <= runs.back().end) {
            runs.back().end = std::max(runs.back().end, run.end);
        } else {
            runs.push_back(run);
        }
    }
    return runs;
}

// Executes `runs` on `decoder`, grouping seekable runs (or one per FFmpeg) and
// combining unseekable runs into a single pass from frame 0.
std::vector<Fingerprints> VideoReads::read_merged(std::vector<FrameRun>& runs, const std::string& decoder,
                                                  const ReadSize& size, const FrameSpan& tail,
                                                  const std::function<bool(const Fingerprints&)>& enough,
                                                  const std::function<void(double)>& progress,
                                                  const CancelToken& cancel) {
    // One decoder pass: either a seeked pass or a single pass from frame 0.
    struct Pass {
        std::vector<std::size_t> runs;
        std::optional<RangeSeek> seek;
    };
    // The last run first: its proof covers the earlier runs, and without one the
    // pass from frame 0 reads those on its way.
    std::vector<std::optional<RangeSeek>> seeks(runs.size());
    for (std::size_t i = runs.size(); i-- > 0;) {
        seeks[i] = proved_seek(runs[i].first, decoder, cancel);
        if (!seeks[i]) {
            break;
        }
    }
    std::vector<Pass> passes;
    std::vector<std::size_t> from_start;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const std::optional<RangeSeek>& seek = seeks[i];
        // A long GOP may put a later window's landing inside a stretch
        // already read from zero. Continue that pass instead of decoding
        // the overlap twice. Preserve the no-whole-reads policy.
        const bool continue_linear = seek && whole_reads_ && decoder != ffmpeg_decodes &&
                                     !from_start.empty() && seek->landed <= runs[from_start.back()].end;
        if (!seek || continue_linear) {
            from_start.push_back(i);
        } else if (passes.empty() || decoder == ffmpeg_decodes) {
            passes.push_back({{i}, seek});
        } else {
            passes.back().runs.push_back(i);
        }
    }
    // Reject deep unseekable reads upfront when whole-video reads are disabled
    // (short reads within the first ~30 s are always allowed via seek_is_worthwhile()).
    if (!whole_reads_ && std::ranges::any_of(from_start, [&](std::size_t i) {
            return runs[i].first > 0 && seek_is_worthwhile(runs[i].first, frame_rate(video_.info));
        })) {
        throw WholeReadNeeded(platform::path_text(video_.info.path.filename()) +
                              " can't be read from the middle, so lining it up means decoding it from its "
                              "start, and reading whole videos to line them up is turned off");
    }
    // A timestamp gap can put the estimated end past EOF. Retain the
    // backup window only on a pass that already decodes through it.
    // Merge it with any overlapping middle checks before feeding the decoder.
    if (whole_reads_ && !enough && tail.lookbehind > 0 && video_.info.nb_frames <= 0 &&
        from_start.size() == runs.size() && tail.first > 0) {
        auto expanded = runs;
        expanded.push_back({std::max(0LL, tail.first - tail.lookbehind), tail.first});
        expanded = merged_runs(std::move(expanded));
        auto result = read_runs(expanded, std::nullopt, decoder, size, enough, progress, cancel);
        runs = std::move(expanded);  // Only publish after success, so retries still prove the original seeks.
        return result;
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
    if (info.is_raw_stream() && !info.timed_raw) {
        throw std::runtime_error("content alignment requires a frame rate");
    }
    if (decoders_.empty()) {
        throw std::runtime_error(platform::path_text(info.path.filename()) + ": " +
                                 unfed_failure(info, FilmGrainRefusal(feed_refusal(info).value_or("no decoder"))).value());
    }
    // Normalize requested spans into [first, end) FrameRuns.
    std::vector<FrameRun> asked;
    for (const FrameSpan& span : spans) {
        const long long first = std::max(0LL, span.first);
        asked.push_back({first, span.max_frames >= to_the_end - first ? to_the_end : first + span.max_frames});
    }
    // `enough` only applies to single-span reads.
    const std::function<bool(const Fingerprints&)> enough_of_one = spans.size() == 1 ? enough : nullptr;
    // Serve from cache if every requested span is already covered.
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
    std::vector<FrameRun> runs = merged_runs(asked);
    std::vector<Fingerprints> read;
    double furthest = 0;  // keep progress monotonic across decoder/seek retries
    const std::function<void(double)> onward = [&](double share) {
        furthest = std::max(furthest, share);
        if (progress) {
            progress(furthest);
        }
    };
    while (true) {
        const std::size_t tried = decoder_;
        try {
            read = read_merged(runs, decoders_[tried], read_size(width, height), spans.front(), enough_of_one, onward,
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
    // Cache only complete reads (not early-stopped by `enough`).
    if (!enough) {
        for (const Fingerprints& whole : read) {
            keep_read(key, whole);
        }
    }
    // Slice each originally requested span out of the merged decoded runs.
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
    // Shared across copies of the reader invoked concurrently from align_with()'s chains.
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
    // Size PSNR confirmation frames to match test aspect ratio, capped at `confirm_width`.
    int width = test_crop ? test_crop->w : test.frame_size().first;
    int height = test_crop ? test_crop->h : test.frame_size().second;
    if (width > options.confirm_width) {
        height = static_cast<int>(std::lround(static_cast<double>(height) * options.confirm_width / width));
        width = options.confirm_width;
    }
    width = std::max(16, width / 2 * 2);
    height = std::max(16, height / 2 * 2);
    // Disable whole-video read optimization when whole_reads is off.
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
