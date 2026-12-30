#include "sound_converter.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vml::app {

SoundConverter::SoundConverter(SoundQueue& queue, AVChannelLayout&& speakers, AVSampleFormat format, int rate)
    : queue_(queue), speakers_(std::exchange(speakers, AVChannelLayout{})), format_(format), rate_(rate),
      frame_bytes_(static_cast<std::size_t>(speakers_.nb_channels * av_get_bytes_per_sample(format))) {
    queue_.reset(frame_bytes_);
}

SoundConverter::~SoundConverter() {
    av_channel_layout_uninit(&input_);
    av_channel_layout_uninit(&speakers_);
}

void SoundConverter::reset() {
    resampler_.reset();
    queue_.clear();
    skip_ = 0;
}

void SoundConverter::start_at(double offset_ms) {
    // Round once in device frames, including any samples still held by the filter.
    const auto frames = static_cast<std::size_t>(std::llround(std::min(std::abs(offset_ms) * rate_ / 1000, 1e15)));
    if (offset_ms < 0) {
        skip_ = frames;
    } else {
        queue_.add_silence(frames);
    }
}

int SoundConverter::configure(const AVFrame& frame) {
    // The first decoded frame can supply a layout the stream header lacked.
    av_channel_layout_uninit(&input_);
    if (frame.ch_layout.order == AV_CHANNEL_ORDER_UNSPEC) {
        av_channel_layout_default(&input_, frame.ch_layout.nb_channels);
    } else if (const int error = av_channel_layout_copy(&input_, &frame.ch_layout); error < 0) {
        return error;
    }
    input_rate_ = frame.sample_rate;
    input_format_ = frame.format;
    SwrContext* context = nullptr;
    const int result = swr_alloc_set_opts2(&context, &speakers_, format_, rate_, &input_,
                                           static_cast<AVSampleFormat>(input_format_), input_rate_, 0, nullptr);
    resampler_.reset(context);
    if (result < 0) return result;
    return swr_init(context);
}

int SoundConverter::append(const AVFrame& frame) {
    if (resampler_) {
        const auto& layout = frame.ch_layout;
        const bool same_layout = layout.order == AV_CHANNEL_ORDER_UNSPEC
                                     ? input_.nb_channels == layout.nb_channels
                                     : av_channel_layout_compare(&input_, &layout) == 0;
        if (input_rate_ != frame.sample_rate || input_format_ != frame.format || !same_layout) {
            if (const int error = finish(); error < 0) return error;
        }
    }
    if (!resampler_) {
        if (const int error = configure(frame); error < 0) return error;
    }
    return convert(frame.extended_data, frame.nb_samples);
}

int SoundConverter::finish() {
    if (!resampler_) return 0;
    int made;
    do {
        made = convert(nullptr, 0);
    } while (made > 0);
    resampler_.reset();
    return made;
}

int SoundConverter::convert(const std::uint8_t* const* input, int count) {
    const int capacity = swr_get_out_samples(resampler_.get(), count);
    if (capacity <= 0) return capacity;
    converted_.resize(static_cast<std::size_t>(capacity) * frame_bytes_);
    std::uint8_t* out = converted_.data();
    const int result = swr_convert(resampler_.get(), &out, capacity, input, count);
    if (result <= 0) return result;

    const auto made = static_cast<std::size_t>(result);
    const auto skipped = std::min(skip_, made);
    skip_ -= skipped;
    queue_.add(converted_.data() + skipped * frame_bytes_, made - skipped);
    return result;
}

}  // namespace vml::app
