#pragma once

#include <algorithm>
#include <map>
#include <optional>

#include "vml/frame_extract.h"

namespace vml::app {

// Wall-clock playback advances at whole frame boundaries. A device audio clock
// uses nearest-frame rounding instead, so its midpoint deadline stays in NativePool.
struct PlaybackClock {
    long long frame = 0;
    std::optional<double> started;

    long long due(double now, double fps) const {
        return started ? frame + static_cast<long long>((now - *started) * fps) : frame;
    }
    double until_next_ms(long long displayed, double fps, double now) const {
        return started ? (*started + static_cast<double>(displayed + 1 - frame) / fps - now) * 1000 : 0;
    }
};

// Keys are reference frame numbers. Before the test starts, hold its first
// picture at its real key instead of filling a bounded queue with duplicates.
inline long long first_playback_frame(const FrameComparison& comparison, FrameSide side) {
    return std::max(0LL, -side_lead(comparison, side));
}

template<class Picture>
struct PlaybackFrames {
    long long first = 0;
    std::map<long long, Picture> frames;

    long long key_at(long long reference) const { return std::max(first, reference); }
    bool contains(long long reference) const { return frames.contains(key_at(reference)); }
    const Picture& at(long long reference) const { return frames.at(key_at(reference)); }
};

// A paused rewind can leave newer frames in both histories.
template<class Visible>
std::optional<long long> newest_common_frame(const Visible& visible, long long target) {
    const auto [source, test] = visible;
    if (!source || !test) return std::nullopt;
    const auto& frames = source->frames;
    auto candidate = frames.upper_bound(target);
    while (candidate != frames.begin()) {
        --candidate;
        if (test->contains(candidate->first)) return candidate->first;
    }
    return std::nullopt;
}

// The FFmpeg fallback has a short history and no device audio clock.
class PlaybackTimeline {
public:
    enum class Wait { buffering, hold_audio, underrun };
    bool buffering() const { return buffering_; }
    long long presented() const { return presented_; }
    long long anchor_frame() const { return clock_.frame; }
    void clear_picture() {
        presented_ = -1;
        reset_audio();
    }
    // Avoid repeatedly starting sound on a decoder slower than real time.
    void hold_audio(double now) { resume_after_ = now + 1.0; }
    bool take_audio_restart(bool playing, double now) {
        if (!playing || !audio_due_ || now < resume_after_) return false;
        audio_due_ = false;
        return true;
    }
    void restart(long long target) {
        clear_picture();
        buffering_ = true;
        seek(target);
    }
    void seek(long long target) { clock_ = {target, std::nullopt}; }
    void play(bool playing, long long target, double now) {
        reset_audio();
        // Resume from the paused picture even while buffering (#220).
        seek(!playing && presented_ >= 0 ? presented_ : target);
        if (playing && (!buffering_ || presented_ >= 0)) clock_.started = now;
    }
    long long due(double now, double fps, bool playing) const {
        return playing ? clock_.due(now, fps) : clock_.frame;
    }

    template<class Visible, class Pool, class Take>
    bool reuse(long long target, const Visible& visible, const Pool& pool, Take take) {
        for (const auto* video : visible) {
            if (!video || video->failure || (!video->contains(target) &&
                video->decoder->latest_frame_number().value_or(-1) < video->key_at(target))) return false;
        }
        take(target);
        // Neighbours that have passed a rewind target cannot catch up.
        if (target < presented_) {
            for (const auto& entry : pool) if (!entry.second.contains(target)) return false;
        }
        for (const auto* video : visible) if (!video->contains(target)) return false;
        seek(target);
        return true;
    }

    bool ended(bool finished, std::optional<long long> queued, std::optional<long long> taken) const {
        return finished && presented_ >= 0 && queued.value_or(-1) <= presented_ && taken.value_or(-1) <= presented_;
    }
    // A repeated pair within tolerance is normal between ticks. Marking it
    // as buffering would restart audio on the next frame.
    bool repeated(long long target, bool playing) {
        if (!behind(target, playing)) return false;
        buffering_ = true;
        return true;
    }
    Wait waiting(long long target, bool playing) {
        buffering_ = true;
        if (!behind(target, playing)) return Wait::buffering;
        return presented_ >= 0 && clock_.started ? Wait::underrun : Wait::hold_audio;
    }
    bool present(long long frame, long long target, bool playing, double now) {
        presented_ = frame;
        if (!behind(target, playing)) return false;
        buffering_ = true;
        clock_ = {frame, now};
        return true;
    }
    bool displayed(bool playing, double now) {
        if (!clock_.started && playing) clock_ = {presented_, now};
        const bool resume = buffering_ && playing;
        audio_due_ = audio_due_ || resume;
        buffering_ = false;
        return resume;
    }

private:
    bool behind(long long target, bool playing) const {
        return playing && target - std::max(0LL, presented_) > 2;
    }
    void reset_audio() {
        audio_due_ = false;
        resume_after_ = 0.0;
    }

    bool audio_due_ = false;
    double resume_after_ = 0.0;
    PlaybackClock clock_;
    long long presented_ = -1;
    bool buffering_ = true;
};

}  // namespace vml::app
