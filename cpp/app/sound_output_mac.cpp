#include "sound_output.h"

#include <AudioToolbox/AudioToolbox.h>
#include <Block.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <vector>

#include "ffmpeg_api.h"
#include "native_soundtrack.h"
#include "sound_queue.h"
#include "vml/app_log.h"

namespace vml::app {
namespace {

// CoreAudio AudioQueue buffers: 4 x 25 ms = 100 ms total, matching Windows.
constexpr int queue_buffers = 4;
constexpr double queue_buffer_ms = 25;

// Mapping between CoreAudio speaker labels and FFmpeg AVChannel (matches FFmpeg's AudioToolbox).
constexpr std::array<std::pair<AudioChannelLabel, AVChannel>, 11> speakers{{
    {kAudioChannelLabel_Left, AV_CHAN_FRONT_LEFT},
    {kAudioChannelLabel_Right, AV_CHAN_FRONT_RIGHT},
    {kAudioChannelLabel_Center, AV_CHAN_FRONT_CENTER},
    {kAudioChannelLabel_LFEScreen, AV_CHAN_LOW_FREQUENCY},
    {kAudioChannelLabel_LeftSurround, AV_CHAN_SIDE_LEFT},
    {kAudioChannelLabel_RightSurround, AV_CHAN_SIDE_RIGHT},
    {kAudioChannelLabel_RearSurroundLeft, AV_CHAN_BACK_LEFT},
    {kAudioChannelLabel_RearSurroundRight, AV_CHAN_BACK_RIGHT},
    {kAudioChannelLabel_CenterSurround, AV_CHAN_BACK_CENTER},
    {kAudioChannelLabel_LeftCenter, AV_CHAN_FRONT_LEFT_OF_CENTER},
    {kAudioChannelLabel_RightCenter, AV_CHAN_FRONT_RIGHT_OF_CENTER},
}};

// Returns true for non-speaker / discrete CoreAudio channel labels (e.g. built-in Mac devices).
bool unlabelled(AudioChannelLabel label) {
    return label == kAudioChannelLabel_Unknown || label == kAudioChannelLabel_Unused ||
           label == kAudioChannelLabel_UseCoordinates || label == kAudioChannelLabel_Discrete ||
           (label >> 16) == 1;  // kAudioChannelLabel_Discrete_N
}

// Default macOS output device's speaker labels and total output latency.
struct OutputDevice {
    std::vector<unsigned> labels;
    double latency_ms = 0;
};

std::optional<AudioObjectID> default_output_device() {
    const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
    AudioObjectID device = kAudioObjectUnknown;
    UInt32 size = sizeof device;
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &where, 0, nullptr, &size, &device) != noErr ||
        device == kAudioObjectUnknown) {
        return std::nullopt;
    }
    return device;
}

// Read a UInt32 CoreAudio property, returning 0 if unavailable.
UInt32 number_of(AudioObjectID object, AudioObjectPropertySelector selector, AudioObjectPropertyScope scope) {
    const AudioObjectPropertyAddress where{selector, scope, kAudioObjectPropertyElementMain};
    UInt32 value = 0;
    UInt32 size = sizeof value;
    return AudioObjectGetPropertyData(object, &where, 0, nullptr, &size, &value) == noErr ? value : 0;
}

// Extract speaker channel labels from an AudioChannelLayout (expanding tags/bitmaps
// via AudioFormatGetProperty), clamped to the buffer's actual byte size.
std::vector<unsigned> labels_of(const AudioChannelLayout& layout, std::size_t bytes) {
    const AudioChannelLayout* spelled = &layout;
    std::vector<char> expanded;
    if (layout.mChannelLayoutTag != kAudioChannelLayoutTag_UseChannelDescriptions) {
        const bool bitmap = layout.mChannelLayoutTag == kAudioChannelLayoutTag_UseChannelBitmap;
        const AudioFormatPropertyID property =
            bitmap ? kAudioFormatProperty_ChannelLayoutForBitmap : kAudioFormatProperty_ChannelLayoutForTag;
        const void* given = bitmap ? static_cast<const void*>(&layout.mChannelBitmap)
                                   : static_cast<const void*>(&layout.mChannelLayoutTag);
        UInt32 size = 0;
        if (AudioFormatGetPropertyInfo(property, sizeof(UInt32), given, &size) != noErr || size == 0) {
            return {};
        }
        expanded.resize(size);
        if (AudioFormatGetProperty(property, sizeof(UInt32), given, &size, expanded.data()) != noErr) {
            return {};
        }
        spelled = reinterpret_cast<const AudioChannelLayout*>(expanded.data());
        bytes = size;
    }
    constexpr std::size_t head = offsetof(AudioChannelLayout, mChannelDescriptions);
    const std::size_t held = bytes < head ? 0 : (bytes - head) / sizeof(AudioChannelDescription);
    std::vector<unsigned> labels;
    for (std::size_t i = 0; i < std::min<std::size_t>(spelled->mNumberChannelDescriptions, held); ++i) {
        labels.push_back(spelled->mChannelDescriptions[i].mChannelLabel);
    }
    return labels;
}

OutputDevice default_output() {
    OutputDevice found;
    const std::optional<AudioObjectID> device = default_output_device();
    if (!device) {
        return found;
    }
    const AudioObjectPropertyAddress layout_at{kAudioDevicePropertyPreferredChannelLayout,
                                               kAudioObjectPropertyScopeOutput, kAudioObjectPropertyElementMain};
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(*device, &layout_at, 0, nullptr, &size) == noErr &&
        size >= offsetof(AudioChannelLayout, mChannelDescriptions)) {
        std::vector<char> bytes(size);
        if (AudioObjectGetPropertyData(*device, &layout_at, 0, nullptr, &size, bytes.data()) == noErr) {
            found.labels = labels_of(*reinterpret_cast<const AudioChannelLayout*>(bytes.data()),
                                     std::min<std::size_t>(size, bytes.size()));
        }
    }
    // Query device + first output stream latency at the device's nominal sample rate.
    const AudioObjectPropertyAddress streams_at{kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput,
                                                kAudioObjectPropertyElementMain};
    AudioStreamID stream = kAudioObjectUnknown;
    UInt32 stream_size = sizeof stream;
    UInt32 stream_frames = 0;
    if (AudioObjectGetPropertyData(*device, &streams_at, 0, nullptr, &stream_size, &stream) == noErr &&
        stream_size >= sizeof stream) {
        stream_frames = number_of(stream, kAudioStreamPropertyLatency, kAudioObjectPropertyScopeGlobal);
    }
    const AudioObjectPropertyAddress rate_at{kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal,
                                             kAudioObjectPropertyElementMain};
    Float64 rate = 0;
    UInt32 rate_size = sizeof rate;
    if (AudioObjectGetPropertyData(*device, &rate_at, 0, nullptr, &rate_size, &rate) != noErr) {
        rate = 0;
    }
    found.latency_ms = output_latency_ms(
        number_of(*device, kAudioDevicePropertyLatency, kAudioObjectPropertyScopeOutput), stream_frames, rate);
    return found;
}

}  // namespace

std::vector<unsigned> soundtrack_output_labels(const std::vector<unsigned>& device_labels) {
    std::vector<unsigned> speakers_found;
    for (const unsigned label : device_labels) {
        if (unlabelled(label)) {
            continue;  // Ignore unlabelled/discrete channels.
        }
        if (ffmpeg_channel_of(label) < 0) {
            return {};  // Unknown speaker label; fall back to stereo.
        }
        if (std::find(speakers_found.begin(), speakers_found.end(), label) != speakers_found.end()) {
            return {};  // Duplicate speaker label; fall back to stereo.
        }
        speakers_found.push_back(label);
    }
    if (speakers_found.size() < 3 || speakers_found.size() > 8) {
        return {};
    }
    return speakers_found;
}

int ffmpeg_channel_of(unsigned label) {
    for (const auto& [speaker, channel] : speakers) {
        if (speaker == label) {
            return static_cast<int>(channel);
        }
    }
    return -1;
}

void soundtrack_output_layout(const std::vector<unsigned>& output, AVChannelLayout* layout) {
    if (output.empty() || av_channel_layout_custom_init(layout, static_cast<int>(output.size())) < 0) {
        av_channel_layout_default(layout, 2);
        return;
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        layout->u.map[i].id = static_cast<AVChannel>(ffmpeg_channel_of(output[i]));
    }
}

double output_latency_ms(unsigned device_frames, unsigned stream_frames, double rate) {
    return rate > 0 ? (static_cast<double>(device_frames) + stream_frames) * 1000 / rate : 0;
}

namespace {

class CoreAudioOutput final : public SoundOutput {
public:
    ~CoreAudioOutput() override;
    QString open(int source_rate, AVChannelLayout& negotiated) override;
    bool needs_reopen() override;
    bool start(SoundQueue& samples, bool enabled, bool ended) override;
    void pause() override { AudioQueuePause(sound_queue_); }
    void reset(bool) override;
    bool pump(SoundQueue& samples, bool enabled, bool ended) override;
    std::optional<double> elapsed_ms() const override;

private:
    bool feed(SoundQueue& samples, bool enabled, bool ended, bool started);
    // AudioQueue buffer-completion callback (fires on this thread's CFRunLoop).
    static void played(void* self, AudioQueueRef queue, AudioQueueBufferRef buffer);
    // CoreAudio AudioQueue targeting the default output at the stream's sample rate.
    AudioQueueRef sound_queue_ = nullptr;
    std::array<AudioQueueBufferRef, queue_buffers> buffers_{};
    std::array<bool, queue_buffers> queued_{};
    // Total frames enqueued since clock reset, and silent underrun frames to
    // subtract from AudioQueue's sample time in elapsed_ms().
    double given_frames_ = 0;
    double starved_frames_ = 0;
    // Active speaker labels (empty = stereo) and output hardware latency (ms).
    std::vector<unsigned> output_;
    double latency_ms_ = 0;
    // Flag set by CoreAudio default-device listener; shared_ptr outlives listener removal.
    std::shared_ptr<std::atomic<bool>> device_changed_ = std::make_shared<std::atomic<bool>>(false);
    AudioObjectPropertyListenerBlock listener_ = nullptr;
    dispatch_queue_t listener_queue_ = nullptr;
    void watch_device();
    int channels_ = 0;
    std::size_t buffer_frames_ = 0;
};

QString CoreAudioOutput::open(int source_rate, AVChannelLayout& negotiated) {
    // Register before opening so a switch during setup isn't missed.
    watch_device();
    const OutputDevice device = default_output();
    output_ = soundtrack_output_labels(device.labels);
    latency_ms_ = device.latency_ms;
    rate_ = source_rate > 0 ? source_rate : 48000;
    // Create AudioQueue with the device's speaker layout (set before allocating
    // buffers so the queue clock starts), falling back to stereo if unsupported.
    const auto make_queue = [this]() {
        channels_ = output_.empty() ? 2 : static_cast<int>(output_.size());
        frame_bytes_ = static_cast<std::size_t>(channels_) * 4;
        AudioStreamBasicDescription format{};
        format.mSampleRate = rate_;
        format.mFormatID = kAudioFormatLinearPCM;
        format.mFormatFlags = kLinearPCMFormatFlagIsFloat | kLinearPCMFormatFlagIsPacked;
        format.mBytesPerPacket = static_cast<UInt32>(frame_bytes_);
        format.mFramesPerPacket = 1;
        format.mBytesPerFrame = static_cast<UInt32>(frame_bytes_);
        format.mChannelsPerFrame = static_cast<UInt32>(channels_);
        format.mBitsPerChannel = 32;
        // Callbacks run on this thread's CFRunLoop in pump().
        if (AudioQueueNewOutput(&format, &CoreAudioOutput::played, this, CFRunLoopGetCurrent(), kCFRunLoopCommonModes, 0,
                                &sound_queue_) != noErr) {
            sound_queue_ = nullptr;
            output_.clear();  // Retry in stereo.
            return false;
        }
        if (output_.empty()) {
            return true;
        }
        std::vector<char> bytes(offsetof(AudioChannelLayout, mChannelDescriptions) +
                                output_.size() * sizeof(AudioChannelDescription));
        auto* layout = reinterpret_cast<AudioChannelLayout*>(bytes.data());
        layout->mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions;
        layout->mNumberChannelDescriptions = static_cast<UInt32>(output_.size());
        for (std::size_t i = 0; i < output_.size(); ++i) {
            layout->mChannelDescriptions[i].mChannelLabel = output_[i];
        }
        if (AudioQueueSetProperty(sound_queue_, kAudioQueueProperty_ChannelLayout, layout,
                                  static_cast<UInt32>(bytes.size())) == noErr) {
            return true;
        }
        AudioQueueDispose(sound_queue_, true);
        sound_queue_ = nullptr;
        output_.clear();  // Fall back to stereo rather than misrouting channels.
        return false;
    };
    // First attempt uses device layout; second retries in stereo if cleared.
    if (!make_queue() && !make_queue()) {
        return QStringLiteral("no sound device");
    }
    app_log::write(app_log::Level::info, "vml.native_playback",
                   "Soundtrack: " + std::to_string(channels_) + " channels to the default output, heard " +
                       std::to_string(std::lround(latency_ms_)) + " ms after the queue plays them");
    buffer_frames_ = static_cast<std::size_t>(std::llround(queue_buffer_ms * rate_ / 1000));
    for (AudioQueueBufferRef& buffer : buffers_) {
        if (AudioQueueAllocateBuffer(sound_queue_, static_cast<UInt32>(buffer_frames_ * frame_bytes_), &buffer) != noErr) {
            return QStringLiteral("the sound device can't play");
        }
    }
    soundtrack_output_layout(output_, &negotiated);
    // A stereo fallback cannot feed a queue already configured for surround.
    if (negotiated.nb_channels != channels_) {
        return QStringLiteral("the sound device can't play");
    }
    return {};
}

CoreAudioOutput::~CoreAudioOutput() {
    if (listener_ != nullptr) {
        // Remove listener and drain its serial queue before freeing `listener_`.
        const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice,
                                               kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        AudioObjectRemovePropertyListenerBlock(kAudioObjectSystemObject, &where, listener_queue_, listener_);
        dispatch_sync(listener_queue_, ^{
                      });
        Block_release(listener_);
        dispatch_release(listener_queue_);
    }
    if (sound_queue_ != nullptr) {
        AudioQueueDispose(sound_queue_, true);  // Also frees allocated buffers.
    }
}

void CoreAudioOutput::watch_device() {
    // Listen for default output device changes to update latency or channel layout.
    listener_queue_ = dispatch_queue_create("vml.soundtrack.device", DISPATCH_QUEUE_SERIAL);
    std::shared_ptr<std::atomic<bool>> changed = device_changed_;
    listener_ = Block_copy(^(UInt32, const AudioObjectPropertyAddress*) {
      changed->store(true);
    });
    const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
    if (AudioObjectAddPropertyListenerBlock(kAudioObjectSystemObject, &where, listener_queue_, listener_) != noErr) {
        Block_release(listener_);
        dispatch_release(listener_queue_);
        listener_ = nullptr;
        listener_queue_ = nullptr;
    }
}

bool CoreAudioOutput::needs_reopen() {
    if (!device_changed_->exchange(false)) {
        return false;
    }
    const OutputDevice device = default_output();
    if (soundtrack_output_labels(device.labels) != output_) {
        return true;
    }
    latency_ms_ = device.latency_ms;
    return false;
}

void CoreAudioOutput::played(void* self, AudioQueueRef queue, AudioQueueBufferRef buffer) {
    auto* player = static_cast<CoreAudioOutput*>(self);
    if (queue != player->sound_queue_) {
        return;  // Stale callback from a disposed queue.
    }
    for (std::size_t index = 0; index < player->buffers_.size(); ++index) {
        if (player->buffers_[index] == buffer) {
            player->queued_[index] = false;
        }
    }
}

void CoreAudioOutput::reset(bool) {
    AudioQueueStop(sound_queue_, true);
    queued_.fill(false);
    given_frames_ = 0;
    starved_frames_ = 0;
}

bool CoreAudioOutput::start(SoundQueue& samples, bool enabled, bool ended) {
    // Prime the buffers before starting the queue clock.
    return feed(samples, enabled, ended, false) && AudioQueueStart(sound_queue_, nullptr) == noErr;
}

bool CoreAudioOutput::pump(SoundQueue& samples, bool enabled, bool ended) {
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.02, true);
    return feed(samples, enabled, ended, true);
}

bool CoreAudioOutput::feed(SoundQueue& samples, bool enabled, bool ended, bool started) {
    for (std::size_t index = 0; index < buffers_.size(); ++index) {
        if (queued_[index]) {
            continue;
        }
        const std::size_t given = ended ? buffer_frames_ : std::min(buffer_frames_, samples.frames());
        if (given == 0) {
            return true;
        }
        AudioQueueBufferRef buffer = buffers_[index];
        const std::size_t from_queue = samples.copy(static_cast<std::uint8_t*>(buffer->mAudioData), given, enabled);
        buffer->mAudioDataByteSize = static_cast<UInt32>(given * frame_bytes_);
        // Account for any silent underrun gap where AudioQueue's clock ran ahead.
        AudioTimeStamp now{};
        if (started && AudioQueueGetCurrentTime(sound_queue_, nullptr, &now, nullptr) == noErr &&
            (now.mFlags & kAudioTimeStampSampleTimeValid) != 0 && now.mSampleTime > given_frames_ + starved_frames_) {
            starved_frames_ = now.mSampleTime - given_frames_;
        }
        if (AudioQueueEnqueueBuffer(sound_queue_, buffer, 0, nullptr) != noErr) {
            return false;
        }
        given_frames_ += static_cast<double>(given);
        queued_[index] = true;
        samples.drop(from_queue);
    }
    return true;
}

std::optional<double> CoreAudioOutput::elapsed_ms() const {
    AudioTimeStamp played{};
    if (AudioQueueGetCurrentTime(sound_queue_, nullptr, &played, nullptr) == noErr &&
        (played.mFlags & kAudioTimeStampSampleTimeValid) != 0 && played.mSampleTime >= 0) {
        // Subtract underrun silence and clamp to actually enqueued frames.
        const double frames = std::clamp(played.mSampleTime - starved_frames_, 0.0, given_frames_);
        // Subtract hardware output latency so the clock reflects heard audio.
        return std::max(0.0, frames * 1000 / rate_ - latency_ms_);
    }
    return std::nullopt;
}

}  // namespace

std::unique_ptr<SoundOutput> make_sound_output() { return std::make_unique<CoreAudioOutput>(); }

}  // namespace vml::app
