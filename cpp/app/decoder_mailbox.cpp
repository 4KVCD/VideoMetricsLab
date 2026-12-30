#include "decoder_mailbox.h"

#include <algorithm>
#include <utility>

namespace vml::app {

void DecoderMailbox::seek(int position_ms) {
    {
        const std::lock_guard lock(mutex_);
        wanted_ms_ = std::max(0, position_ms);
        ++seeks_asked_;
        ended_ = false;  // Clear any unpolled EOF from before this seek
    }
    changed_.notify_all();
}

bool DecoderMailbox::seeking() const {
    const std::lock_guard lock(mutex_);
    return seeks_made_ < seeks_asked_;
}

NativeFramePtr DecoderMailbox::try_pull() {
    NativeFramePtr frame;
    {
        const std::lock_guard lock(mutex_);
        if (frames_.empty()) {
            return nullptr;
        }
        frame = std::move(frames_.front());
        frames_.pop_front();
    }
    changed_.notify_all();
    return frame;
}

NativeUpdate DecoderMailbox::poll() {
    const std::lock_guard lock(mutex_);
    NativeUpdate update;
    update.decoding = std::exchange(decoding_, std::nullopt);
    update.error = std::exchange(error_, std::nullopt);
    update.ended = std::exchange(ended_, false);
    return update;
}

std::optional<int> DecoderMailbox::first_frame_ms() const {
    const std::lock_guard lock(mutex_);
    return first_frame_ms_;
}

void DecoderMailbox::cancel() {
    {
        const std::lock_guard lock(mutex_);
        cancelled_ = true;
    }
    changed_.notify_all();
}

std::optional<DecoderMailbox::Seek> DecoderMailbox::take_seek() {
    const std::lock_guard lock(mutex_);
    if (!seek_due()) {
        return std::nullopt;
    }
    frames_.clear();
    return Seek{*std::exchange(wanted_ms_, std::nullopt), seeks_asked_};
}

void DecoderMailbox::seek_made(const Seek& seek) {
    const std::lock_guard lock(mutex_);
    seeks_made_ = std::max(seeks_made_, seek.number);
}

bool DecoderMailbox::cancelled() const {
    const std::lock_guard lock(mutex_);
    return cancelled_;
}

bool DecoderMailbox::overtaken() const {
    const std::lock_guard lock(mutex_);
    return cancelled_ || wanted_ms_.has_value();
}

bool DecoderMailbox::wait_for_room() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return cancelled_ || seek_due() || frames_.size() < decoder_ready_frames; });
    return !cancelled_ && !seek_due();
}

void DecoderMailbox::wait_for_seek() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return cancelled_ || seek_due(); });
}

void DecoderMailbox::set_first_frame(int file_ms) {
    const std::lock_guard lock(mutex_);
    first_frame_ms_ = file_ms;
}

void DecoderMailbox::deliver(NativeFramePtr frame, std::optional<std::int64_t> hold_at) {
    NativeFramePtr held;
    if (hold_at) {
        auto earlier = std::make_shared<NativeFrame>(*frame);
        earlier->time_ns = *hold_at;
        held = std::move(earlier);
    }
    const std::lock_guard lock(mutex_);
    if (held) {
        frames_.push_back(std::move(held));
    }
    frames_.push_back(std::move(frame));
}

void DecoderMailbox::say_decoding(playback::NativeDecoding decoding) {
    const std::lock_guard lock(mutex_);
    decoding_ = std::move(decoding);
}

void DecoderMailbox::fail(const QString& error) {
    const std::lock_guard lock(mutex_);
    error_ = error;
}

void DecoderMailbox::say_ended() {
    const std::lock_guard lock(mutex_);
    if (seeks_made_ == seeks_asked_) {
        ended_ = true;
    }
}

}  // namespace vml::app
