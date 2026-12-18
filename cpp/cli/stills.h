// Worst-frame still export (`--stills`, vml/stills.h) and lazy FFmpeg lookup.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "report.h"
#include "test_video.h"
#include "vml/ffmpeg_tools.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

namespace vml::cli {

// Lazily resolves FFmpeg for still extraction (reusing `compare`'s probed tool
// or locating it once from `settings` on first use so runs without stills skip probing).
class StillsFfmpeg {
public:
    explicit StillsFfmpeg(ToolStatus found) : tool_(std::move(found)) {}
    explicit StillsFfmpeg(const Settings& settings) : settings_(&settings) {}

    // Returns the FFmpeg executable path; throws std::runtime_error if FFmpeg cannot run.
    const std::string& path();

private:
    const Settings* settings_ = nullptr;  // Settings used for lazy lookup until `tool_` is populated.
    std::optional<ToolStatus> tool_;
};

// Extracts reference, test, and side-by-side PNG stills into `folder` for each
// video with results, storing output metadata in `video.stills` for JSON output.
// Continues across per-video errors and returns false if any video failed.
bool write_stills(std::vector<TestVideo>& videos, StillsFfmpeg& stills_ffmpeg, const std::string& from,
                  std::size_t count, const SegmentRules& rules, const std::filesystem::path& folder,
                  const Reporter& reporter);

}  // namespace vml::cli
