// What passes between the window and the thread decoding one video for Video
// Compare's native playback (native_decoder.h): the seeks asked for, the
// frames ready, and what there is to say (how it is decoded, its end, an
// error). Its lock is its own, held for no longer than each call takes but
// while one of the two waits.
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
    // ---- The window's side.

    // Asks for the frames from `position_ms` on, in place of any seek not yet
    // made.
    void seek(int position_ms);
    // Whether the last seek asked for is still to be made.
    bool seeking() const;
    NativeFramePtr try_pull();
    NativeUpdate poll();
    std::optional<int> first_frame_ms() const;
    // Ends the decoding: both waits below, too.
    void cancel();

    // ---- The decoder's thread's side.

    struct Seek {
        int position_ms = 0;
        int number = 0;  // how many were asked for, this one the last
    };
    // The seek to make now, if any: one can be made only once the first frame
    // says where the video starts (set_first_frame). The frames ready are
    // dropped: none from before it is given.
    std::optional<Seek> take_seek();
    // `seek` was made: what comes now is from there.
    void seek_made(const Seek& seek);
    bool cancelled() const;
    // Whether to stop making a seek: cancelled, or another was asked for.
    bool overtaken() const;
    // Waits while the frame ready is not taken yet; false once cancelled or a
    // seek can be made.
    bool wait_for_room();
    // Waits, at the video's end, until cancelled or a seek can be made.
    void wait_for_seek();

    void set_first_frame(int file_ms);
    void deliver(NativeFramePtr frame);
    void say_decoding(playback::NativeDecoding decoding);
    void fail(const QString& error);
    // The end of what was decoded: not said where a seek was asked for since,
    // which starts decoding again elsewhere. Said, playback ended where it was
    // sought to, and Play was undone at every tick until the next seek
    // (issue #220).
    void say_ended();

private:
    // With the lock held.
    bool seek_due() const { return wanted_ms_.has_value() && first_frame_ms_.has_value(); }

    mutable std::mutex mutex_;
    std::condition_variable changed_;  // a seek asked for, a frame taken, cancelled
    std::deque<NativeFramePtr> frames_;
    bool cancelled_ = false;
    std::optional<int> wanted_ms_;  // a seek asked for, not yet taken
    int seeks_asked_ = 0;
    int seeks_made_ = 0;
    std::optional<int> first_frame_ms_;  // on the file's timeline
    // New since the last poll.
    std::optional<playback::NativeDecoding> decoding_;
    std::optional<QString> error_;
    bool ended_ = false;
};

}  // namespace vml::app
