// What --timeout does as the command goes (its deadline: Deadlines, in
// vml/deadlines.h).
#pragma once

namespace vml::cli {

// Where the command is, for what Ctrl+C, --timeout and the end of the
// standard input (--cancel-on-stdin-eof) do: outside the run (the videos
// read, the results written), the command ends at once; during the run
// (the videos scored, and the frames of those answered by their saved
// scores counted), the run is cancelled and what finished is given; once
// the results are given (a notification sent, test streams recorded),
// nothing but Ctrl+C ends it. While the files' bitrate is read after the
// run, for the reports' statistics (reading_bitrate), the reading is stopped
// and the results are still given, as the run left them.
enum class RunStage { outside, running, reading_bitrate, results_given };

// What --timeout does when it falls due in `stage`: ends the command at
// once (outside the run), cancels the run, or nothing: once the results
// are given, which say the run was not timed out, or once the run was
// cancelled already (Ctrl+C, the input's end), whose exit code (130) a
// timeout during its cancel does not change.
// stop_reading: the bitrate's reading stopped (reading_bitrate), which
// leaves the run as it ended.
enum class TimeoutAction { end_command, cancel_run, stop_reading, nothing };
TimeoutAction on_run_timeout(RunStage stage, bool cancelled);

}  // namespace vml::cli
