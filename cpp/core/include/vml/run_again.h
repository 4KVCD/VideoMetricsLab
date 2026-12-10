// A task made again another way where its first way may have given it wrong or missing frames: on the CPU, where the
// GPU's video decoding is found wrong (run_vmaf, run_resample_test, run_perceptual_task); from the videos' start,
// where FFmpeg read a range from a seek it cannot check (score_pair, the resolution test's FFmpeg run).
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

// What a task's scoring tells rescored_on_cpu_if_distrusted.
struct DistrustedDecoding {
    std::function<bool()> from_gpu;                       // its scores may come from the GPU's pictures
    // Its videos decoded on the CPU from now on (decode_on_cpu); `restart`: whether it had begun already
    std::function<void(const std::string& reason, Restart restart)> to_cpu;
    // A size change that stopped it (VideoSizeChanged): throws where it ends the task, else takes it in to be made
    // again
    std::function<void(const VideoSizeChanged&)> on_size_change;
    // Asked once the GPU's decoding was found wrong as it ran: whether its scores so far may come from wrong
    // pictures. Where not, they stand, and it is not made again. Empty: they may
    std::function<bool()> may_be_wrong{};
    // Its scores so far, of passes that have finished, count no more: it is made again, or cancelled where it would
    // have been. Empty for a task that reports none before its end
    std::function<void()> drop_scores{};

    void drop() const {
        if (drop_scores) {
            drop_scores();
        }
    }
};

// The task's `attempt()`, with its videos decoded on the CPU (to_cpu) where the GPU's video decoding was found wrong
// earlier in the run (gpu_decoding_distrusted), and made again so where it is found wrong while the task runs,
// maybe by another video: its scores, or its failure, may come from wrong pictures (FFmpeg's -hwaccel does not
// notice them), unless it knows better (may_be_wrong). A size change makes it again as on_size_change says; a Cancel
// and its other failures end it.
template <class Attempt>
auto rescored_on_cpu_if_distrusted(const Attempt& attempt, const DistrustedDecoding& task, const CancelToken& cancel) {
    bool off = false;  // decoding on the CPU already, the GPU's having been found wrong
    while (true) {
        if (const std::optional<std::string> distrusted = gpu_decoding_distrusted();
            !off && distrusted && task.from_gpu()) {
            task.to_cpu(*distrusted, Restart::none);
            off = true;
        }
        // Made again if the GPU's decoding is found wrong as it runs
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
        task.drop();  // before the cancel is looked at, which keeps the scores there are
        cancel.throw_if_cancelled();
        task.to_cpu(*gpu_decoding_distrusted(), Restart::other_decoder);
        off = true;
    }
}

// The run's `attempt()`, made once more from the videos' start (range seeks off for the run: turn_off_range_seek)
// where it failed (VmafRunError) and `seeked()` says FFmpeg read a range from a seek, which it cannot check picture
// by picture (ffmpeg_range_seek): a video really cut short then fails for good. Read from the start already, the
// same again would fail the same way: its failure is thrown as it is.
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
