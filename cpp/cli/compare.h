// The `compare` subcommand: scores test videos against reference videos across
// all supported CPU and GPU metrics, sharing the saved-results cache (metric_cache.h)
// with the GUI so cached metrics are reused unless `--recalculate` is passed.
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

// Runs `compare` with `chosen` settings and returns the CLI exit code.
// `gpu_from_settings` is true when the GPU came from settings rather than --gpu or VML_GPU.
int compare(const CompareArguments& arguments, const ChosenSettings& chosen, bool gpu_from_settings, Session& session);

// Writes a top-level error JSON document when `compare` fails before scoring
// any videos (e.g. unreadable --batch or --settings). Skips paths containing
// per-video template placeholders.
void write_error_json(const CompareArguments& arguments, const std::string& error, const std::string& code);

// Expands `--name` output filename templates for each test video in `videos`
// using `fields`, `{test}`, and `{sequence}` (from batch row or reference stem).
void name_files(std::vector<TestVideo>& videos, const std::filesystem::path& reference, const std::string& name,
                NameFields fields);

// Returns a warning note if `video` is a secondary variant (from `--scale-to both`
// or `--film-grain both`) omitted from `--scores-csv` to avoid duplicate bitrate points.
std::optional<std::string> another_take_left_out(const TestVideo& video);

// Returns the reason `video` was excluded from `--scores-csv` (matching the GUI
// BD-rate tab's rate_refusal_reason), or std::nullopt if it is included.
std::optional<std::string> not_in_scores_file(const std::string& video, const ComparisonResult& result);

}  // namespace vml::cli
