// One pair's job, planned by one set of rules for the window and the command
// line: the options a run of the asked metrics calculates with, the saved
// scores it keeps, what the pair needs before its saved scores are looked
// up (pair_setup), and the job that calculates the rest (pair_job).
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/job_runner.h"
#include "vml/metric_cache.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// The options a run of `metric_keys` calculates with: every FFmpeg-bound
// metric (metric_definition(key).ffmpeg_binding: the planes, VMAF's
// switch, PSNR, SSIM, ...) on exactly when asked, those libvmaf
// takes as features listed in `metric_keys` order.
VmafOptions options_for_metrics(VmafOptions options, const std::vector<std::string>& metric_keys);

// The saved scores a run of `metric_keys` keeps instead of calculating them
// again: reusable() (metric_cache.h) of `specs`, the request's, then
// keep_exact_lumas. `gpu_can_score` is each program's own answer: the
// window's never probes.
MetricResultSet kept_scores(const ComparisonResult& saved, const std::vector<MetricRequestSpec>& specs,
                            const std::vector<std::string>& metric_keys, const PerceptualBackends& backends,
                            const std::function<bool(const std::string&)>& gpu_can_score,
                            const std::vector<ColourTags>& infos);

// What a pair needs before its saved scores are looked up.
struct PairSetup {
    VmafOptions options;        // with VMAF's model resolved
    bool share_decode = false;  // shares_decode (ffmpeg_run.h)
    bool share_vship = false;   // feeds_vship (metric_places.h)
};

// Checks that `test` can be compared with `source` as `options` ask (not for
// a resolution test, which compares the source with itself), sizes the
// comparison, resolves VMAF's model, and decides whether the two share one
// decode (asking this PC's decoders, remembered for `ffmpeg`, only when a
// video may be decoded on the GPU). Throws the reason the two cannot be
// compared, or that subsampling would score none of the range's frames where
// one of `metric_keys` follows it (frame_coverage).
PairSetup pair_setup(const VideoInfo& source, const VideoInfo& test, VmafOptions options,
                     const std::vector<std::string>& metric_keys, const std::string& ffmpeg);

// The job that calculates what `metric_keys` asks for and `kept` (the saved
// scores kept, of `saved`) lacks: its GPU answers (answered before the run,
// so no probe is waited for here), its tasks, and the job, named after
// `path`, the test video's file. `saved` is passed on as given.
VmafJob pair_job(const VideoInfo& source, const VideoInfo& test, PairSetup setup,
                 const std::vector<std::string>& metric_keys, const PerceptualBackends& backends,
                 const CvvdpSettings& cvvdp, std::optional<ComparisonResult> saved, MetricResultSet kept,
                 const std::filesystem::path& path);

}  // namespace vml
