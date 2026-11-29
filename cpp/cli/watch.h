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
// nothing but Ctrl+C ends it.
enum class RunStage { outside, running, results_given };

// What --timeout does when it falls due in `stage`: ends the command at
// once (outside the run), cancels the run, or nothing: once the results
// are given, which say the run was not timed out, or once the run was
// cancelled already (Ctrl+C, the input's end), whose exit code (130) a
// timeout during its cancel does not change.
enum class TimeoutAction { end_command, cancel_run, nothing };
TimeoutAction on_run_timeout(RunStage stage, bool cancelled);

}  // namespace vml::cli
