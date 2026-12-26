#pragma once

#include <algorithm>
#include <optional>

namespace vml::app {

// Pure FFmpeg pair scheduler. All timestamps come from the caller's monotonic
// clock. The view owns rendering and audio, never the scheduling policy.
class PlaybackTimeline {
public:
    enum class Wait { buffering, hold_audio, underrun };
    bool buffering() const { return buffering_; }
    long long presented() const { return presented_; }
    long long anchor_frame() const { return frame_; }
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
    void seek(long long target) {
        frame_ = target;
        start_.reset();
    }
    void play(bool playing, long long target, double now) {
        reset_audio();
        // Resume from the paused picture even while buffering (#220).
        seek(!playing && presented_ >= 0 ? presented_ : target);
        if (playing && (!buffering_ || presented_ >= 0)) start_ = now;
    }
    long long due(double now, double fps, bool playing) const {
        return playing && start_ ? frame_ + static_cast<long long>((now - *start_) * fps) : frame_;
    }

    template<class Visible, class Pool, class Take>
    bool reuse(long long target, const Visible& visible, const Pool& pool, Take take) {
        for (const auto* video : visible) {
            if (!video || video->failure || (!video->frames.contains(target) &&
                video->decoder->latest_frame_number().value_or(-1) < target)) return false;
        }
        take(target);
        // Neighbours that have passed a rewind target cannot catch up.
        if (target < presented_) {
            for (const auto& entry : pool) if (!entry.second.frames.contains(target)) return false;
        }
        for (const auto* video : visible) if (!video->frames.contains(target)) return false;
        seek(target);
        return true;
    }

    bool ended(bool finished, std::optional<long long> queued, std::optional<long long> taken) const {
        return finished && presented_ >= 0 && queued.value_or(-1) <= presented_ && taken.value_or(-1) <= presented_;
    }
    Wait waiting(long long target, bool playing) {
        buffering_ = true;
        if (!playing || target - std::max(0LL, presented_) <= tolerance) return Wait::buffering;
        return presented_ >= 0 && start_ ? Wait::underrun : Wait::hold_audio;
    }
    bool present(long long frame, long long target, bool playing, double now) {
        presented_ = frame;
        const bool behind = playing && target - frame > tolerance;
        if (behind) {
            buffering_ = true;
            frame_ = frame;
            start_ = now;
        }
        return behind;
    }
    bool displayed(bool playing, double now) {
        if (!start_ && playing) {
            frame_ = presented_;
            start_ = now;
        }
        const bool resume = buffering_ && playing;
        audio_due_ = audio_due_ || resume;
        buffering_ = false;
        return resume;
    }

private:
    void reset_audio() {
        audio_due_ = false;
        resume_after_ = 0.0;
    }

    bool audio_due_ = false;
    double resume_after_ = 0.0;
    static constexpr int tolerance = 2;
    long long frame_ = 0;
    long long presented_ = -1;
    bool buffering_ = true;
    std::optional<double> start_;
};

}  // namespace vml::app
