// Retry wrappers for tasks whose decoded frames may be suspect: re-runs on CPU
// if GPU decoding becomes distrusted, or from frame 0 if a seeked FFmpeg pass fails.
#pragma once

#include <exception>
#include <functional>
#include <optional>
#include <string>

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_frames.h"
#include "vml/run_status.h"
#include "vml/size_changes.h"

namespace vml {

// Callbacks supplied by a task to rescored_on_cpu_if_distrusted().
struct DistrustedDecoding {
    std::function<bool()> from_gpu;  // true if task may consume GPU-decoded frames
    // Switches the task to CPU decoding (`restart` indicates whether it already started).
    std::function<void(const std::string& reason, Restart restart)> to_cpu;
    // Handles VideoSizeChanged (either rethrows or updates state for retry).
    std::function<void(const VideoSizeChanged&)> on_size_change;
    // Optional filter checked after GPU distrust; returning false keeps existing scores.
    std::function<bool()> may_be_wrong{};
    // Withdraws any partial scores already emitted before retrying or cancelling.
    std::function<void()> drop_scores{};

    void drop() const {
        if (drop_scores) {
            drop_scores();
        }
    }
};

// Runs `attempt()`, switching to CPU decoding if GPU decoding is already
// distrusted or becomes distrusted mid-run (e.g., by another concurrent video),
// and retrying on VideoSizeChanged. Drops suspect partial scores before retry/cancel.
template <class Attempt>
auto rescored_on_cpu_if_distrusted(const Attempt& attempt, const DistrustedDecoding& task, const CancelToken& cancel) {
    bool off = false;  // true once switched to CPU decoding
    while (true) {
        if (const std::optional<std::string> distrusted = gpu_decoding_distrusted();
            !off && distrusted && task.from_gpu()) {
            task.to_cpu(*distrusted, Restart::none);
            off = true;
        }
        // Check whether GPU decoding became distrusted during this attempt.
        const auto found_wrong = [&task, watched = !off && task.from_gpu()] {
            return watched && gpu_decoding_distrusted() && (!task.may_be_wrong || task.may_be_wrong());
        };
        try {
            auto result = attempt();
            if (!found_wrong()) {
                return result;
            }
        } catch (const VideoSizeChanged& changed) {
            task.drop();
            task.on_size_change(changed);
            continue;
        } catch (const Cancelled&) {
            if (found_wrong()) {
                task.drop();
            }
            throw;
        } catch (const std::exception&) {
            if (!found_wrong()) {
                throw;
            }
        }
        task.drop();  // withdraw suspect scores before cancel check preserves partial results
        cancel.throw_if_cancelled();
        task.to_cpu(*gpu_decoding_distrusted(), Restart::other_decoder);
        off = true;
    }
}

// Retries `attempt()` once from frame 0 (disabling range seeks for the run) if
// it throws VmafRunError while `seeked()` is true; otherwise rethrows immediately.
template <class Attempt, class Seeked>
auto again_from_start_if_seeked(const Attempt& attempt, const Seeked& seeked, const StatusCallback& on_status) {
    try {
        return attempt();
    } catch (const VmafRunError& error) {
        if (!seeked()) {
            throw;
        }
        turn_off_range_seek(error.what());
        if (on_status) {
            on_status(decoding_again_status(error.what()));
        }
    }
    return attempt();
}

}  // namespace vml
