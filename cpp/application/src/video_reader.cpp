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
        info = rules.fps ? timed_raw_stream(std::move(info), *rules.fps, rules.ffprobe, cancel, collect)
                         : raw_stream_as_found(std::move(info), rules.ffprobe, cancel, collect);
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

std::shared_ptr<VideoReads> VideoReads::start(TaskPool& pool, std::vector<std::filesystem::path> paths,
                                              Read read, Listener listener) {
    auto reads = std::make_shared<VideoReads>(Private{}, pool, std::move(paths), std::move(read), std::move(listener));
    // No listener can run until the entire batch has been accepted.
    const std::lock_guard batch(reads->mutex_);
    try {
        if (reads->entries_.empty()) {
            pool.submit([reads] {
                std::unique_lock lock(reads->mutex_);
                reads->settle(lock);
            }, TaskPool::When::now);
        }
        for (std::size_t i = 0; i < reads->entries_.size(); ++i) {
            pool.submit([reads, i] { reads->run(i); }, TaskPool::When::now);
            ++reads->queued_;
        }
    } catch (...) {
        reads->done_ = true;
        throw;
    }
    return reads;
}

VideoReads::VideoReads(Private, TaskPool& pool, std::vector<std::filesystem::path> paths, Read read,
                       Listener listener)
    : pool_(pool), read_(std::move(read)), listener_(std::move(listener)) {
    entries_.reserve(paths.size());
    for (auto& path : paths) {
        entries_.push_back({{std::move(path), std::nullopt, nullptr}, {}});
    }
}

void VideoReads::cancel() {
    {
        const std::lock_guard lock(mutex_);
        if (done_ || cancelled_) return;
        cancelled_ = true;
    }
    cancel_token_.cancel();
    // Finalize promptly even if optional work is queued behind unrelated probes.
    try {
        pool_.submit([self = shared_from_this()] {
            std::unique_lock lock(self->mutex_);
            self->settle(lock);
        }, TaskPool::When::first);
    } catch (...) {
        // The next queued or running worker will settle the batch.
    }
}

void VideoReads::wait() {
    platform::blocking_call("video reads' wait");
    std::unique_lock lock(mutex_);
    done_changed_.wait(lock, [this] { return done_; });
}

void VideoReads::run(std::size_t index) {
    std::unique_lock lock(mutex_);
    --queued_;
    if (done_) return;
    if (cancelled_) {
        settle(lock);
        return;
    }
    ++running_;
    lock.unlock();
    // Each worker owns one entry until the stage is over.
    auto& [result, sample] = entries_[index];
    const bool probing = !sample;
    std::optional<VideoInfo> estimate;
    try {
        if (probing) {
            result.info = read_(result.path, cancel_token_, sample);
        } else {
            estimate = sample(result.path, cancel_token_);
        }
    } catch (...) {
        if (probing) result.failure = std::current_exception();
        // A failed sample leaves the probed rate in place.
    }
    if (!probing || result.failure) sample = {};

    lock.lock();
    if (!cancelled_) {
        if (estimate) result.info->take_bit_rate(*estimate);
        if ((probing && listener_.read) || (estimate && listener_.sampled)) {
            lock.unlock();
            if (probing) {
                tell([&] { listener_.read(index, result); });
            } else {
                tell([&] { listener_.sampled(index, *estimate); });
            }
            lock.lock();
        }
    }
    --running_;
    settle(lock);
}

void VideoReads::settle(std::unique_lock<std::mutex>& lock) {
    if (done_ || running_ || (!cancelled_ && queued_)) return;
    if (!all_read_told_) {
        all_read_told_ = true;
        if (listener_.all_read) {
            ++running_;
            lock.unlock();
            tell(listener_.all_read);
            lock.lock();
            --running_;
        }
        if (!cancelled_) {
            for (std::size_t i = 0; i < entries_.size(); ++i) {
                if (!entries_[i].sample) continue;
                try {
                    pool_.submit([self = shared_from_this(), i] { self->run(i); }, TaskPool::When::later);
                    ++queued_;
                } catch (...) {
                    entries_[i].sample = {};  // Optional work. Only wait for accepted tasks.
                }
            }
            if (queued_) return;
        }
    }
    done_ = true;
    done_changed_.notify_all();
    if (listener_.done) {
        lock.unlock();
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
    auto probe = [rules = std::move(rules)](const std::filesystem::path& path, const CancelToken& cancel,
                                           VideoReads::Sample& sample) {
        if (rules.rate_sample_now || rules.scan != StreamScan::every_codec) {
            return read_video(path, rules, cancel, nullptr);
        }
        // Only the deferred reader needs to recognize a replacement between passes.
        const auto stamp = platform::file_stamp(path);
        ProbeForRateSample data;
        VideoInfo info = read_video(path, rules, cancel, &data);
        if (!data.probe.empty()) {  // probe_video only fills data for an outstanding sample.
            sample = [stamp, data = std::move(data), ffprobe = rules.ffprobe](
                         const auto& file, const CancelToken& token) -> std::optional<VideoInfo> {
                auto estimate = sampled_video_rate(file, data, ffprobe, token);
                if (estimate && platform::file_stamp(file) != stamp) return std::nullopt;
                return estimate;
            };
        }
        return info;
    };
    return VideoReads::start(pool_, std::move(paths), std::move(probe), std::move(listener));
}

}  // namespace vml
