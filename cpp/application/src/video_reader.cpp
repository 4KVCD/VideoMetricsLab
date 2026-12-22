#include "vml/video_reader.h"

#include <algorithm>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_detect.h"
#include "vml/gpu_frames.h"
#include "vml/platform/blocking_calls.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// Probes `path` according to `rules`: handles raw YUV via explicit metadata,
// probes containerized/raw bitstreams with ffprobe, resolves raw stream timing,
// and runs scan_stream_start() for film grain and decoder flags.
VideoInfo read_video(const std::filesystem::path& path, const ReadRules& rules, const CancelToken& cancel,
                     ProbeForRateSample* for_sample) {
    if (is_raw_yuv(path)) {
        if (!rules.size || !rules.pix_fmt || !rules.fps) {
            throw RawYuvDetailsMissing();
        }
        VideoInfo info = probe_raw_yuv(path, *rules.size, *rules.pix_fmt, *rules.fps, rules.ffprobe, cancel);
        info.film_grain = 0u;  // Raw YUV carries no film-grain metadata.
        return info;
    }
    const auto scans = [&rules](const VideoInfo& video) {
        const std::string codec = ascii_lower(video.codec_name);
        return !rules.ffmpeg.empty() &&
               (rules.scan == StreamScan::every_codec || codec == "h264" || codec == "vvc");
    };
    // Run initial-frame scan and early-timestamp check in parallel with
    // probe_video's secondary reads (skipped for raw streams and AV2).
    std::optional<StreamStart> start;
    std::vector<AlongsideProbe> alongside;
    alongside.emplace_back([&](const VideoInfo& probed, const CancelToken& token) {
        if (scans(probed)) {
            start = scan_stream_start(probed, rules.ffmpeg, token);
        }
    });
    if (rules.timestamps_repeat) {
        alongside.emplace_back([&rules, &path](const VideoInfo&, const CancelToken& token) {
            timestamps_repeat_early(rules.ffprobe, path, [&token] { return token.cancelled(); });
        });
    }
    VideoInfo info = probe_video(path, rules.ffprobe, cancel,
                                 rules.rate_sample_now ? RateSample::now : RateSample::later, for_sample, alongside);
    std::string prefix;
    if (info.is_raw_stream()) {
        auto* collect = !start && scans(info) ? &prefix : nullptr;
        info = rules.fps ? timed_raw_stream(std::move(info), *rules.fps, rules.ffprobe, cancel, rules.raw_end, collect)
                         : raw_stream_as_found(std::move(info), rules.ffprobe, cancel, rules.raw_end, collect);
    }
    if (scans(info)) {
        if (!start) {
            start = scan_stream_start(info, rules.ffmpeg, cancel, prefix);
        }
        info.film_grain = start->film_grain;
        info.monochrome_h264 = start->monochrome_h264;
        info.vvc_palette = start->vvc_palette;
    }
    return info;
}

}  // namespace

RawYuvDetailsMissing::RawYuvDetailsMissing()
    : std::runtime_error(
          "A raw YUV file records no picture size, pixel format or frame rate, so it cannot be read without them.") {}

std::string VideoRead::error() const {
    if (!failure) {
        return {};
    }
    try {
        std::rethrow_exception(failure);
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "an unknown error";
    }
}

// ------------------------------------------------------------------ VideoReads

std::shared_ptr<VideoReads> VideoReads::start(TaskPool& pool, std::vector<std::filesystem::path> paths, Read read,
                                              Sample sample, Listener listener) {
    auto reads = std::make_shared<VideoReads>(Private{}, pool, std::move(paths), std::move(read), std::move(sample),
                                              std::move(listener));
    if (reads->results_.empty()) {
        pool.submit([reads] { reads->settle(); }, TaskPool::When::now);  // Fire all_read/done on the pool.
    }
    for (std::size_t i = 0; i < reads->results_.size(); ++i) {
        pool.submit([reads] { reads->read_next(); }, TaskPool::When::now);
    }
    return reads;
}

VideoReads::VideoReads(Private, TaskPool& pool, std::vector<std::filesystem::path> paths, Read read, Sample sample,
                       Listener listener)
    : pool_(pool), read_(std::move(read)), sample_(std::move(sample)), listener_(std::move(listener)) {
    results_.reserve(paths.size());
    for (std::filesystem::path& path : paths) {
        results_.push_back({std::move(path), std::nullopt, nullptr});
    }
}

void VideoReads::cancel() {
    {
        const std::lock_guard lock(mutex_);
        if (done_ || cancelled_) {
            return;
        }
        cancelled_ = true;
    }
    cancel_token_.cancel();
    // Finalize on the pool (front of queue) rather than inline so cancelling
    // from a listener thread never re-entrantly invokes all_read() inside cancel().
    pool_.submit([self = shared_from_this()] { self->settle(); }, TaskPool::When::first);
}

void VideoReads::wait() {
    platform::blocking_call("video reads' wait");
    std::unique_lock lock(mutex_);
    done_changed_.wait(lock, [this] { return done_; });
}

void VideoReads::read_next() {
    std::size_t index = 0;
    {
        const std::lock_guard lock(mutex_);
        if (cancelled_ || next_read_ >= results_.size()) {
            return;  // Already claimed by another worker or cancelled.
        }
        index = next_read_++;
        ++running_;
    }
    VideoRead read{results_[index].path, std::nullopt, nullptr};
    try {
        read.info = read_(index, cancel_token_);
    } catch (...) {
        read.failure = std::current_exception();  // Includes Cancelled when aborted.
    }
    bool tell_it = false;
    {
        const std::lock_guard lock(mutex_);
        results_[index] = read;
        tell_it = !cancelled_;
    }
    if (tell_it && listener_.read) {
        tell([&] { listener_.read(index, read); });
    }
    {
        const std::lock_guard lock(mutex_);
        --running_;
        ++reads_ended_;
    }
    settle();
}

void VideoReads::sample_next() {
    std::size_t index = 0;
    {
        const std::lock_guard lock(mutex_);
        if (cancelled_ || next_sample_ >= to_sample_.size()) {
            return;
        }
        index = to_sample_[next_sample_++];
        ++running_;
    }
    std::optional<VideoInfo> estimate;
    try {
        estimate = sample_(index, cancel_token_);
    } catch (...) {
        // Ignore cancellation or sampling errors; the video keeps its probed bitrate.
    }
    bool tell_it = false;
    if (estimate) {
        const std::lock_guard lock(mutex_);
        if (!cancelled_) {
            results_[index].info->take_bit_rate(*estimate);
            tell_it = true;
        }
    }
    if (tell_it && listener_.sampled) {
        tell([&] { listener_.sampled(index, *estimate); });
    }
    {
        const std::lock_guard lock(mutex_);
        --running_;
        ++samples_ended_;
    }
    settle();
}

void VideoReads::settle() {
    std::unique_lock lock(mutex_);
    if (done_ || running_ > 0) {
        return;  // Defer settlement to the last active worker.
    }
    if (!all_read_told_) {
        if (!cancelled_ && reads_ended_ < results_.size()) {
            return;
        }
        all_read_told_ = true;
        if (listener_.all_read) {
            ++running_;  // Hold settlement/cancellation until all_read() finishes.
            lock.unlock();
            tell(listener_.all_read);
            lock.lock();
            --running_;
        }
        if (!cancelled_) {
            for (std::size_t i = 0; i < results_.size(); ++i) {
                if (results_[i].info) {
                    to_sample_.push_back(i);
                }
            }
            for (std::size_t i = 0; i < to_sample_.size(); ++i) {
                pool_.submit([self = shared_from_this()] { self->sample_next(); }, TaskPool::When::later);
            }
        }
    }
    if (running_ > 0 || (!cancelled_ && samples_ended_ < to_sample_.size())) {
        return;
    }
    done_ = true;
    done_changed_.notify_all();
    if (listener_.done) {
        lock.unlock();  // `done_` prevents re-settlement, so no `running_` guard needed.
        tell(listener_.done);
    }
}

void VideoReads::tell(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& error) {
        app_log::write(app_log::Level::error, "vml.video_reader", std::string("A reader's listener failed: ") +
                                                                      error.what());
    } catch (...) {
        app_log::write(app_log::Level::error, "vml.video_reader", "A reader's listener failed");
    }
}

// ----------------------------------------------------------------- VideoReader

// Cap concurrent probes at 8 to avoid thrashing disk I/O.
VideoReader::VideoReader() : pool_(std::clamp(std::thread::hardware_concurrency(), 1u, 8u)) {}

std::shared_ptr<VideoReads> VideoReader::read(std::vector<std::filesystem::path> paths, ReadRules rules,
                                              VideoReads::Listener listener) {
    // Per-video state carried from stage 1 (probe) to stage 2 (bitrate sample),
    // including the pre-read file stamp so replaced files are not sampled.
    struct Slot {
        std::optional<platform::FileStamp> stamp;
        ProbeForRateSample for_sample;
        bool wants_sample = false;
    };
    auto slots = std::make_shared<std::vector<Slot>>(paths.size());
    auto shared_rules = std::make_shared<const ReadRules>(std::move(rules));
    auto shared_paths = std::make_shared<const std::vector<std::filesystem::path>>(paths);
    VideoReads::Read read = [slots, shared_rules, shared_paths](std::size_t index, const CancelToken& cancel) {
        Slot& slot = (*slots)[index];
        const std::filesystem::path& path = (*shared_paths)[index];
        slot.stamp = platform::file_stamp(path);
        VideoInfo info = read_video(path, *shared_rules, cancel, &slot.for_sample);
        // Skip stage-2 sampling if stage 1 already ran it (`rate_sample_now`).
        slot.wants_sample = !shared_rules->rate_sample_now && shared_rules->scan == StreamScan::every_codec &&
                            needs_rate_sample(info);
        return info;
    };
    VideoReads::Sample sample = [slots, shared_rules, shared_paths](
                                    std::size_t index, const CancelToken& cancel) -> std::optional<VideoInfo> {
        const Slot& slot = (*slots)[index];
        if (!slot.wants_sample) {
            return std::nullopt;
        }
        const std::filesystem::path& path = (*shared_paths)[index];
        std::optional<VideoInfo> estimate = sampled_video_rate(path, slot.for_sample, shared_rules->ffprobe, cancel);
        if (estimate && platform::file_stamp(path) == slot.stamp) {
            return estimate;
        }
        return std::nullopt;
    };
    return VideoReads::start(pool_, std::move(paths), std::move(read), std::move(sample), std::move(listener));
}

}  // namespace vml
