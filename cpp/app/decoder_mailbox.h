// Thread-safe mailbox between the GUI thread and a native playback decoder thread
// (native_decoder.h): coordinates seek requests, decoded frame delivery, and status updates.
#pragma once

#include <QString>

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

#include "native_frame.h"
#include "playback_status.h"

namespace vml::app {

// What changed since the last poll: the way of decoding, an error, the video's end.
struct NativeUpdate {
    std::optional<playback::NativeDecoding> decoding;
    std::optional<QString> error;
    bool ended = false;
};

class DecoderMailbox {
public:
    // ---- GUI thread API.

    // Requests decoding from `position_ms`, superseding any pending seek.
    void seek(int position_ms);
    bool seeking() const;
    NativeFramePtr try_pull();
    NativeUpdate poll();
    std::optional<int> first_frame_ms() const;
    void cancel();

    // ---- Decoder thread API.

    struct Seek {
        int position_ms = 0;
        int number = 0;  // Monotonic sequence number of this seek request
    };
    // Takes the pending seek once `first_frame_ms_` is known, clearing stale queued frames.
    std::optional<Seek> take_seek();
    void seek_made(const Seek& seek);
    bool cancelled() const;
    // Returns true if the current seek/decode has been cancelled or superseded by a newer seek.
    bool overtaken() const;
    // Blocks while the ready queue is full; returns false if cancelled or a seek is pending.
    bool wait_for_room();
    // Blocks at EOF until cancelled or a seek is requested.
    void wait_for_seek();

    void set_first_frame(int file_ms);
    // A delayed first picture is also shown at hold_at, sharing its surface.
    void deliver(NativeFramePtr frame, std::optional<std::int64_t> hold_at = std::nullopt);
    void say_decoding(playback::NativeDecoding decoding);
    void fail(const QString& error);
    // Marks EOF unless a newer seek has arrived since `seeks_made_` (avoids stale EOF after seek).
    void say_ended();

private:
    // Caller must hold `mutex_`.
    bool seek_due() const { return wanted_ms_.has_value() && first_frame_ms_.has_value(); }

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<NativeFramePtr> frames_;
    bool cancelled_ = false;
    std::optional<int> wanted_ms_;
    int seeks_asked_ = 0;
    int seeks_made_ = 0;
    std::optional<int> first_frame_ms_;  // First frame timestamp on the file's timeline
    // Pending updates cleared on poll().
    std::optional<playback::NativeDecoding> decoding_;
    std::optional<QString> error_;
    bool ended_ = false;
};

}  // namespace vml::app
