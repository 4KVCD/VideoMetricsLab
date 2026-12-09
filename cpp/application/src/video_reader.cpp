#include "vml/video_reader.h"

#include <algorithm>
#include <cstdint>
#include <system_error>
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

// A file's size and time written, which change when it is replaced.
using FileStamp = std::pair<std::uintmax_t, std::optional<long long>>;
FileStamp file_stamp(const std::filesystem::path& file) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(file, error);
    return {error ? 0 : size, platform::modified_ns(file)};
}

// The video at `path` as `rules` read it: a raw YUV file as pictures of the
// size, pixel format and rate they give; any other video as ffprobe reads it
// (its rate, where it states none, left for sampled_video_rate: `for_sample`),
// a raw stream timed at the rules' rate, else at the one it stores, else at
// none (VideoInfo::frame_rate_unknown); its first frames read, as the rules'
// scan says, for its film grain and whether it is monochrome H.264
// (scan_stream_start reads a timed stream: a raw stream's after its timing,
// any other's beside probe_video's reads). Whether it is scored with its film
// grain is its caller's choice, made after.
VideoInfo read_video(const std::filesystem::path& path, const ReadRules& rules, const CancelToken& cancel,
                     ProbeForRateSample* for_sample) {
    if (is_raw_yuv(path)) {
        if (!rules.size || !rules.pix_fmt || !rules.fps) {
            throw RawYuvDetailsMissing();
        }
        VideoInfo info = probe_raw_yuv(path, *rules.size, *rules.pix_fmt, *rules.fps, rules.ffprobe, cancel);
        info.film_grain = 0u;  // raw pictures carry no film grain message
        return info;
    }
    const auto scans = [&rules](const VideoInfo& video) {
        return !rules.ffmpeg.empty() &&
               (rules.scan == StreamScan::every_codec || ascii_lower(video.codec_name) == "h264");
    };
    // Beside the reads that follow the format's (probe_video), each a short program run: the scan, and the
    // timestamps' question. Not for a raw stream, timed first (below), nor AV2, read by the app.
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
    if (info.is_raw_stream()) {
        info = rules.fps ? timed_raw_stream(std::move(info), *rules.fps, rules.ffprobe, cancel)
                         : raw_stream_as_found(std::move(info), rules.ffprobe, cancel);
    }
    if (scans(info)) {
        if (!start) {
            start = scan_stream_start(info, rules.ffmpeg, cancel);
        }
        info.film_grain = start->film_grain;
        info.monochrome_h264 = start->monochrome_h264;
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
        pool.submit([reads] { reads->settle(); }, TaskPool::When::now);  // told all_read, on the pool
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
    // Ended on the pool, ahead of every other task: on this thread, all_read
    // would reach a caller that cancels from the thread it is told on as a
    // call within cancel(), before the reads told already.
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
            return;  // a task queued for a video now read by another, or not to be read
        }
        index = next_read_++;
        ++running_;
    }
    VideoRead read{results_[index].path, std::nullopt, nullptr};
    try {
        read.info = read_(index, cancel_token_);
    } catch (...) {
        read.failure = std::current_exception();  // Cancelled too, only once cancelled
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
        // Cancelled, or a failure of its own: the video keeps the rate it was read with.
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
        return;  // the last to end settles it
    }
    if (!all_read_told_) {
        if (!cancelled_ && reads_ended_ < results_.size()) {
            return;
        }
        all_read_told_ = true;
        if (listener_.all_read) {
            ++running_;  // a cancel meanwhile waits for the call to end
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
        lock.unlock();  // done_ is set: nothing settles the batch again, so the call needs no count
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

VideoReader::VideoReader() : pool_(std::clamp(std::thread::hardware_concurrency(), 1u, 8u)) {}
// (A few at once: more only slow each other down reading the disk.)

std::shared_ptr<VideoReads> VideoReader::read(std::vector<std::filesystem::path> paths, ReadRules rules,
                                              VideoReads::Listener listener) {
    // What a video's read leaves for its rate's sample: the file's stamp
    // before the read (a file replaced since gives no sample), and what
    // ffprobe read of it, so that the sample reads only its packets.
    struct Slot {
        FileStamp stamp;
        ProbeForRateSample for_sample;
        bool wants_sample = false;
    };
    auto slots = std::make_shared<std::vector<Slot>>(paths.size());
    auto shared_rules = std::make_shared<const ReadRules>(std::move(rules));
    auto shared_paths = std::make_shared<const std::vector<std::filesystem::path>>(paths);
    VideoReads::Read read = [slots, shared_rules, shared_paths](std::size_t index, const CancelToken& cancel) {
        Slot& slot = (*slots)[index];
        const std::filesystem::path& path = (*shared_paths)[index];
        slot.stamp = file_stamp(path);
        VideoInfo info = read_video(path, *shared_rules, cancel, &slot.for_sample);
        // A sample read with the rest (rate_sample_now) still leaves its rate an estimate: none is asked again.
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
        if (estimate && file_stamp(path) == slot.stamp) {
            return estimate;
        }
        return std::nullopt;
    };
    return VideoReads::start(pool_, std::move(paths), std::move(read), std::move(sample), std::move(listener));
}

}  // namespace vml
