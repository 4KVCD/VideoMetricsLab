#include "playback_worker.h"

#include <deque>
#include <chrono>
#include <map>
#include <mutex>
#include <exception>
#include <string_view>
#include <utility>

#include "vml/ffmpeg_tools.h"
#include "vml/frame_extract.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"

namespace vml::app {

namespace {

// Maximum recycled RGBA buffers kept per worker (covers queued + history + in-flight).
constexpr std::size_t spare_frames = 4;

// Short-lived cache of playback modes that failed with 0 frames so seeks/loops
// don't repeatedly retry broken GPU paths; expires after `failed_way_seconds`
// in case the failure was transient (e.g. NVDEC session limit or VRAM pressure).
struct FailedWays {
    struct Failure {
        QString error;
        std::chrono::steady_clock::time_point when;
    };
    std::mutex mutex;
    std::map<std::string, Failure> errors;
};

constexpr std::chrono::seconds failed_way_seconds{60};

FailedWays& failed_ways() {
    static FailedWays ways;
    return ways;
}

// Build a cache key from the frame-0 FFmpeg command (captures file, side,
// colours, size, decoder, and mode while ignoring seek position).
std::string way_key(const std::vector<std::string>& command) {
    std::string key;
    for (const std::string& word : command) {
        key += word;
        key += '\x1f';
    }
    return key;
}

// Thread-safe ring buffer of the last `most` stderr lines from a child process.
class LineTail {
public:
    explicit LineTail(std::size_t most) : most_(most) {}

    void add(std::string_view line) {
        const std::lock_guard lock(mutex_);
        lines_.emplace_back(line);
        if (lines_.size() > most_) {
            lines_.pop_front();
        }
    }
    std::string text() const {
        const std::lock_guard lock(mutex_);
        std::string said;
        for (const std::string& line : lines_) {
            said += line + "\n";
        }
        return said;
    }

private:
    const std::size_t most_;
    mutable std::mutex mutex_;
    std::deque<std::string> lines_;
};

}  // namespace

StreamDecodeWorker::StreamDecodeWorker(std::string ffmpeg, FrameComparison comparison, FrameSide side,
                                       long long start_frame, PreviewColorSettings colors,
                                       std::optional<HardwareDecoding> plan, std::optional<Size> maximum,
                                       QObject* parent)
    : PlaybackDecoder(parent),
      ffmpeg_(std::move(ffmpeg)),
      comparison_(std::move(comparison)),
      side_(side),
      start_frame_(start_frame),
      colors_(colors),
      plan_(std::move(plan)),
      maximum_(maximum) {}

StreamDecodeWorker::~StreamDecodeWorker() {
    cancel();
    wait();
}

void StreamDecodeWorker::cancel() {
    {
        const std::lock_guard lock(mutex_);
        cancelled_ = true;
    }
    changed_.notify_all();
    cancel_.cancel();  // Terminate FFmpeg subprocess.
}

std::vector<PlaybackFrame> StreamDecodeWorker::drain_through(long long frame) {
    std::vector<PlaybackFrame> due;
    {
        const std::lock_guard lock(mutex_);
        while (!frames_.empty() && frames_.front().number <= frame) {
            due.push_back(std::move(frames_.front()));
            frames_.pop_front();
        }
    }
    if (!due.empty()) {
        // Notify only when space actually opened (avoids waking a paused worker every tick).
        changed_.notify_all();
    }
    return due;
}

void StreamDecodeWorker::recycle(FramePixels pixels) {
    const std::lock_guard lock(mutex_);
    if (spare_.size() < spare_frames && pixels && pixels->size() == frame_bytes_) {
        spare_.push_back(std::move(pixels));
    }
}

std::optional<long long> StreamDecodeWorker::latest_frame_number() const {
    const std::lock_guard lock(mutex_);
    return frames_.empty() ? std::nullopt : std::optional(frames_.back().number);
}

bool StreamDecodeWorker::ended() const {
    const std::lock_guard lock(mutex_);
    return ended_;
}

QString StreamDecodeWorker::error() const {
    const std::lock_guard lock(mutex_);
    return error_;
}

FramePixels StreamDecodeWorker::buffer() {
    std::size_t bytes = 0;
    {
        const std::lock_guard lock(mutex_);
        if (!spare_.empty()) {
            FramePixels pixels = std::move(spare_.back());
            spare_.pop_back();
            return pixels;
        }
        bytes = frame_bytes_;
    }
    return std::make_shared<std::vector<unsigned char>>(bytes);
}

bool StreamDecodeWorker::put(long long frame, FramePixels pixels) {
    // Block while 3 frames are queued; returns false if cancelled.
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return frames_.size() < 3 || cancelled_; });
    if (cancelled_) {
        return false;
    }
    frames_.push_back({frame, std::move(pixels)});
    return true;
}

void StreamDecodeWorker::run() {
    const Size size = playback_dimensions(comparison_, maximum_);
    {
        const std::lock_guard lock(mutex_);
        frame_bytes_ = static_cast<std::size_t>(size.first) * static_cast<std::size_t>(size.second) * 4;
    }
    const HardwareDecoding plan = plan_ ? *plan_
                                        : plan_hardware_decoding(DecoderSnapshot::for_ffmpeg(ffmpeg_).get(),
                                                                 GpuVendor::automatic, comparison_.source_info,
                                                                 comparison_.distorted_info,
                                                                 MacGpuDecoding::off);  // see MacGpuDecoding
    const std::optional<std::string>& accel = side_ == FrameSide::source ? plan.source : plan.distorted;
    std::vector<QString> errors;
    long long next_frame = start_frame_;
    const std::vector<PlaybackProcessing> modes = playback_modes(accel);
    for (const PlaybackProcessing processing : modes) {
        if (cancelled()) {
            return;
        }
        // Skip modes that recently failed with 0 frames (always try the last fallback).
        std::string key;
        try {
            key = way_key(build_playback_command(ffmpeg_, comparison_, side_, 0, colors_, plan, maximum_, processing));
        } catch (const std::exception&) {
        }
        if (!key.empty() && processing != modes.back()) {
            const std::lock_guard lock(failed_ways().mutex);
            if (const auto found = failed_ways().errors.find(key); found != failed_ways().errors.end()) {
                if (std::chrono::steady_clock::now() - found->second.when < failed_way_seconds) {
                    errors.push_back(found->second.error);
                    continue;
                }
                failed_ways().errors.erase(found);  // Cache entry expired; retry.
            }
        }
        const std::optional<Attempt> attempt = try_decoding(processing, plan, next_frame, errors);
        if (!attempt) {
            return;
        }
        if (attempt->gave_frames && attempt->error.isEmpty() && attempt->exit_code == 0) {
            const std::lock_guard lock(mutex_);
            ended_ = true;
            return;
        }
        // Continue from `next_frame` on the next fallback mode (preserving queued frames).
        const QString detail = QString::fromStdString(
            explain_ffmpeg_error(std::string(python_strip(replace_invalid_utf8(attempt->error_output)))));
        errors.push_back(!detail.isEmpty()          ? detail
                         : !attempt->error.isEmpty() ? attempt->error
                                                     : QStringLiteral("Decoder produced no frames."));
        // Cache only real failures (not a clean EOF with 0 frames at stream end).
        if (!key.empty() && !attempt->gave_frames && (!attempt->error.isEmpty() || attempt->exit_code != 0)) {
            const std::lock_guard lock(failed_ways().mutex);
            failed_ways().errors[key] = {errors.back(), std::chrono::steady_clock::now()};
        }
    }
    QString error = errors.empty() ? QStringLiteral("Decoder produced no frames.") : errors.back();
    {
        const std::lock_guard lock(mutex_);
        error_ = error;
    }
    emit failed(error.right(1500));
}

bool StreamDecodeWorker::cancelled() const {
    const std::lock_guard lock(mutex_);
    return cancelled_;
}

// Run FFmpeg in `processing` mode starting at `next_frame`; returns nullopt if cancelled.
std::optional<StreamDecodeWorker::Attempt> StreamDecodeWorker::try_decoding(PlaybackProcessing processing,
                                                                            const HardwareDecoding& plan,
                                                                            long long& next_frame,
                                                                            const std::vector<QString>& errors) {
    const auto tail = std::make_shared<LineTail>(30);
    platform::ProcessOptions options;
    options.output_pipe_bytes = platform::frame_pipe_bytes;
    options.on_error_line = [tail](std::string_view line) { tail->add(line); };
    Attempt attempt;
    try {
        platform::ChildProcess process = platform::ChildProcess::start(
            build_playback_command(ffmpeg_, comparison_, side_, next_frame, colors_, plan, maximum_, processing,
                                   seek_timing_at(ffmpeg_, comparison_, side_,
                                                  std::max(0LL, video_frame(comparison_, side_, next_frame)), cancel_)),
            options);
        const CancelToken::Attached attached = cancel_.attach(process);
        if (!read_frames(process, processing, next_frame, errors, attempt)) {
            return std::nullopt;
        }
        if (cancelled()) {
            return std::nullopt;
        }
        attempt.exit_code = process.wait();
    } catch (const std::exception& failure) {
        attempt.error = QString::fromUtf8(failure.what());
    }
    if (cancelled()) {
        return std::nullopt;
    }
    attempt.error_output = tail->text();
    return attempt;
}

// Read raw RGBA frames from `process` stdout into the queue, emitting ready() on frame 1.
bool StreamDecodeWorker::read_frames(platform::ChildProcess& process, PlaybackProcessing processing,
                                     long long& next_frame, const std::vector<QString>& errors, Attempt& attempt) {
    while (!cancelled()) {
        FramePixels pixels = buffer();
        const std::size_t read = process.read_full(pixels->data(), frame_bytes_);
        if (read != frame_bytes_) {
            if (read > 0) {
                attempt.error = QStringLiteral("Decoder returned a truncated frame.");
            }
            return true;
        }
        if (!attempt.gave_frames) {
            attempt.gave_frames = true;
            emit ready({processing, errors.empty() ? QString() : errors.back().split('\n').front().left(180)});
        }
        if (!put(next_frame, std::move(pixels))) {
            return false;
        }
        ++next_frame;
    }
    return true;
}

}  // namespace vml::app
