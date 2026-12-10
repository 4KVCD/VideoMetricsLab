// The compare command: the test videos against the reference, as the
// Python app's command line compares them (vmaf_app/cli.py).
//
// It calculates FFmpeg's metrics: VMAF v0.6.1, NEG and v1 on the CPU in
// the app with its libvmaf-fast (or FFmpeg's libvmaf where that fails),
// VMAF, NEG and v1 on the GPU with Vulkan or libvmaf's CUDA code, and PSNR,
// SSIM and XPSNR in the app or with FFmpeg's filters, a video's VMAF on the
// GPU beside its other metrics on the CPU;
// SSIMULACRA2, Butteraugli and CVVDP (on each --cvvdp-display) on the GPU
// with Vship; and SSIMULACRA2 and Butteraugli on the CPU with the app's own
// engines. What it cannot do yet (FFmpeg pairing the frames, with
// VML_VMAF_PIPES=canvas) it says, and exits with code 2, rather than giving
// other answers than the Python app would.
// Scores are read from and saved to the app's saved scores (metric_cache.h),
// which the window shares: a score saved before is not calculated again
// (unless --recalculate), and every result is saved as it comes in.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "arguments.h"
#include "common.h"
#include "compare_options.h"
#include "file_names.h"
#include "path_arguments.h"
#include "vml/cvvdp.h"
#include "vml/options.h"
#include "vml/platform/system.h"
#include "vml/results.h"
#include "vml/settings.h"
#include "vml/video.h"

namespace vml::cli {

struct TestVideo;

// Runs the compare command with `chosen` settings; returns the exit code.
// `gpu_from_settings`: the GPU scored on is the settings' (no --gpu, and
// none named in the environment). `session`: the process's (session.h).
int compare(const CompareArguments& arguments, const ChosenSettings& chosen, bool gpu_from_settings, Session& session);

// --json: the error document (error_document) of a run that compared
// nothing, as its results would be written (to standard output for "-"):
// the --batch list or the --settings file not read. Nothing where the path
// has a field that needs the videos, which name_paths refuses.
void write_error_json(const CompareArguments& arguments, const std::string& error, const std::string& code);

// --name's file names of `videos`, compared with `reference`, each after
// `name` with `fields` and its own: {test}, and {sequence} its --batch
// row's (TestVideo::batch_row), else the reference's name.
void name_files(std::vector<TestVideo>& videos, const std::filesystem::path& reference, const std::string& name,
                NameFields fields);

// --scores-csv's line for the second take of a file (TestVideo::variant:
// --scale-to both's other direction, --film-grain both's other choice): left
// out, as bdrate leaves --json's variant_of entries out, so the file is one
// point of its curve, not two at the same rate. Nothing for a file's own video.
std::optional<std::string> another_take_left_out(const TestVideo& video);

// --scores-csv's line for a test video (`video`, as the tables name it) whose
// scores give no rate: why it is not in the file (rate_refusal_reason, the
// BD-rate tab's reason). Nothing for one that is in it.
std::optional<std::string> not_in_scores_file(const std::string& video, const ComparisonResult& result);

}  // namespace vml::cli
