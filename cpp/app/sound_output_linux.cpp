#include "sound_output.h"

#include <pulse/pulseaudio.h>

#include <algorithm>
#include <chrono>
#include <thread>

#include "ffmpeg_api.h"
#include "sound_queue.h"

namespace vml::app {
namespace {

using namespace std::chrono_literals;

// All callbacks and stream access run on the soundtrack thread. Never wait
// for the sound server in a blocking write or drain during seek or shutdown.
class PulseOutput final : public SoundOutput {
public:
    ~PulseOutput() override {
        if (stream_) {
            pa_stream_disconnect(stream_);
            pa_stream_unref(stream_);
        }
        if (context_) {
            pa_context_disconnect(context_);
            pa_context_unref(context_);
        }
        if (loop_) pa_mainloop_free(loop_);
    }

    QString open(int source_rate, AVChannelLayout& layout) override {
        rate_ = source_rate > 0 && source_rate <= static_cast<int>(PA_RATE_MAX) ? source_rate : 48000;
        const pa_sample_spec format{PA_SAMPLE_FLOAT32NE, static_cast<uint32_t>(rate_), 2};
        frame_bytes_ = pa_frame_size(&format);
        loop_ = pa_mainloop_new();
        if (loop_) context_ = pa_context_new(pa_mainloop_get_api(loop_), "VideoMetricsLab");
        if (!context_ || pa_context_connect(context_, nullptr, PA_CONTEXT_NOAUTOSPAWN, nullptr) < 0 ||
            !wait([&] { return pa_context_get_state(context_) == PA_CONTEXT_READY; })) {
            return QStringLiteral("Cannot connect to PulseAudio");
        }
        stream_ = pa_stream_new(context_, "Video Compare", &format, nullptr);
        const auto bytes = [&](unsigned ms) { return static_cast<uint32_t>(pa_usec_to_bytes(ms * 1000, &format)); };
        const pa_buffer_attr buffer{UINT32_MAX, bytes(60), 0, bytes(10), UINT32_MAX};
        const auto flags = static_cast<pa_stream_flags_t>(PA_STREAM_START_CORKED | PA_STREAM_AUTO_TIMING_UPDATE |
                                                         PA_STREAM_INTERPOLATE_TIMING | PA_STREAM_ADJUST_LATENCY);
        if (!stream_ || pa_stream_connect_playback(stream_, nullptr, &buffer, flags, nullptr, nullptr) < 0 ||
            !wait([&] { return pa_stream_get_state(stream_) == PA_STREAM_READY; })) {
            return QStringLiteral("Cannot open PulseAudio playback stream");
        }
        av_channel_layout_default(&layout, format.channels);
        return {};
    }

    bool start(SoundQueue& queue, bool enabled, bool ended) override {
        return pump(queue, enabled, ended) && command(pa_stream_cork(stream_, 0, completed, this));
    }

    void pause() override { healthy_ = healthy_ && command(pa_stream_cork(stream_, 1, completed, this)); }

    void reset(bool started) override {
        if (started) pause();
        healthy_ = healthy_ && command(pa_stream_flush(stream_, completed, this));
        no_timing_since_.reset();
        accepted_ = 0;
        heard_ = 0;
    }

    bool pump(SoundQueue& queue, bool enabled, bool ended) override {
        if (!healthy_ || !dispatch()) return false;
        const auto bytes = pa_stream_writable_size(stream_);
        if (bytes == static_cast<size_t>(-1)) return false;
        const auto frames = std::min(bytes / frame_bytes_, ended ? static_cast<size_t>(rate_ / 20) : queue.frames());
        if (frames) {
            void* data = nullptr;
            size_t size = frames * frame_bytes_;
            if (pa_stream_begin_write(stream_, &data, &size) < 0) return false;
            const auto count = data ? std::min(frames, size / frame_bytes_) : size_t{0};
            if (!count) {
                if (data) pa_stream_cancel_write(stream_);
                std::this_thread::sleep_for(2ms);
            } else {
                const auto used = queue.copy(static_cast<uint8_t*>(data), count, enabled);
                if (pa_stream_write(stream_, data, count * frame_bytes_, nullptr, 0, PA_SEEK_RELATIVE) < 0) {
                    pa_stream_cancel_write(stream_);
                    return false;
                }
                queue.drop(used);
                accepted_ += count;
            }
        } else {
            std::this_thread::sleep_for(2ms);
        }
        pa_usec_t latency = 0;
        int negative = 0;
        if (pa_stream_get_latency(stream_, &latency, &negative) == 0) {
            no_timing_since_.reset();
            const auto submitted = static_cast<double>(accepted_) * 1000.0 / rate_;
            heard_ = std::max(heard_, submitted - (negative ? 0.0 : static_cast<double>(latency) / 1000.0));
        } else {
            const auto now = std::chrono::steady_clock::now();
            if (!no_timing_since_) no_timing_since_ = now;
            if (now - *no_timing_since_ > 750ms) return false;
        }
        return true;
    }

    std::optional<double> elapsed_ms() const override { return heard_; }

private:
    bool dispatch() {
        return pa_mainloop_iterate(loop_, 0, nullptr) >= 0 && PA_CONTEXT_IS_GOOD(pa_context_get_state(context_)) &&
               (!stream_ || PA_STREAM_IS_GOOD(pa_stream_get_state(stream_)));
    }

    template<class Done>
    bool wait(Done done) {
        const auto deadline = std::chrono::steady_clock::now() + 750ms;
        while (!done()) {
            if (!dispatch() || std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(1ms);
        }
        return true;
    }

    static void completed(pa_stream*, int success, void* data) {
        static_cast<PulseOutput*>(data)->success_ = success != 0;
    }

    bool command(pa_operation* operation) {
        if (!operation) return false;
        success_ = false;
        const bool finished = wait([&] { return pa_operation_get_state(operation) != PA_OPERATION_RUNNING; });
        if (!finished) pa_operation_cancel(operation);
        pa_operation_unref(operation);
        return finished && success_;
    }

    pa_mainloop* loop_ = nullptr;
    pa_context* context_ = nullptr;
    pa_stream* stream_ = nullptr;
    bool healthy_ = true;
    bool success_ = false;
    uint64_t accepted_ = 0;
    double heard_ = 0;
    std::optional<std::chrono::steady_clock::time_point> no_timing_since_;
};

}  // namespace

std::unique_ptr<SoundOutput> make_sound_output() { return std::make_unique<PulseOutput>(); }

}  // namespace vml::app
