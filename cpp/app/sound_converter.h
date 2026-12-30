#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ffmpeg_handles.h"
#include "sound_queue.h"

namespace vml::app {

// One device format for the lifetime of an open output. A seek discards
// the filter history, whereas EOF and a source format change preserve it.
class SoundConverter {
public:
    SoundConverter(SoundQueue& queue, AVChannelLayout&& speakers, AVSampleFormat format, int rate);
    ~SoundConverter();
    SoundConverter(const SoundConverter&) = delete;
    SoundConverter& operator=(const SoundConverter&) = delete;

    void reset();
    // A positive offset pads late audio. A negative one trims decoded preroll.
    void start_at(double offset_ms);
    // Return a negative FFmpeg error on failure.
    int append(const AVFrame& frame);
    int finish();

private:
    int configure(const AVFrame& frame);
    int convert(const std::uint8_t* const* input, int count);

    SoundQueue& queue_;
    AVChannelLayout speakers_;
    AVSampleFormat format_;
    int rate_;
    std::size_t frame_bytes_;
    std::size_t skip_ = 0;
    std::vector<std::uint8_t> converted_;

    OwnedResampler resampler_;
    AVChannelLayout input_{};
    int input_rate_ = 0;
    int input_format_ = AV_SAMPLE_FMT_NONE;
};

}  // namespace vml::app
