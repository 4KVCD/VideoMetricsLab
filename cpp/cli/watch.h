// Timeout decision logic for `--timeout` across CLI lifecycle stages
// (deadlines tracked in vml/deadlines.h).
#pragma once

namespace vml::cli {

// Execution phase used to decide how Ctrl+C, `--timeout`, and stdin EOF behave:
// - outside: probing inputs or writing results (exits immediately)
// - running: scoring videos or counting cached frames (cancels cleanly and emits partial results)
// - reading_bitrate: post-run bitrate stats probing (aborts probing only, keeps full results)
// - results_given: post-output notifications/recording (only Ctrl+C interrupts)
enum class RunStage { outside, running, reading_bitrate, results_given };

// Action taken when `--timeout` expires in `stage`:
// - end_command: exit immediately (outside)
// - cancel_run: cancel active run (running, unless already cancelled by Ctrl+C/EOF)
// - stop_reading: cancel post-run bitrate probing only (reading_bitrate)
// - nothing: ignore timeout (results_given, or already cancelled so exit code 130 stays intact)
enum class TimeoutAction { end_command, cancel_run, stop_reading, nothing };
TimeoutAction on_run_timeout(RunStage stage, bool cancelled);

}  // namespace vml::cli
