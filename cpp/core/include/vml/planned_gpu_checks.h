// The GPU checks a run's plans read (those of task_plan.h's GpuAnswers among
// them), asked before planning.
#pragma once

#include <set>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/options.h"

namespace vml {

struct ChildWarmUp;  // isolated.h

// The GPU checks a run's plans read, so that both programs ask them before planning, all at once (each starts a
// process of its own, of up to seconds: VMAF v1's takes 4.5 s on an RTX 5090 with no answer kept), and planning
// never waits for a probe: the Vship builds whose GPU SSIMULACRA2 and Butteraugli set to the GPU, or CVVDP (Vship
// only), ask for; VMAF's check for VMAF or VMAF NEG on the GPU, or a metric that follows its engine
// (plan_asks_vulkan_engine); VMAF v1's for VMAF v1 on the GPU. Which decoders FFmpeg and the GPUs have is not one:
// callers ask it themselves (DecodingCapabilities::remembered keeps no failed answer, so a "ready" test of it could
// wait forever).
struct GpuChecks {
    std::set<VshipBuild> vship;
    bool vmaf = false;
    bool v1 = false;
    bool gpu_kind = false;  // whether the GPU is a small integrated one (small_integrated_gpu): any GPU metric
};
GpuChecks gpu_checks_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                         const PerceptualBackends& perceptual_backends);
// `more`'s checks added to `into`'s: a run of several videos.
void add(GpuChecks& into, const GpuChecks& more);
// What a run's children started ahead warm up (ChildrenAhead, isolated.h) for a video: the GPU's Vulkan driver for a
// metric on the GPU (checks.gpu_kind). `into` gets a video's more: a run of several.
void add_child_warm_up(ChildWarmUp& into, const GpuChecks& checks);
// Whether every check `checks` has is answered and kept: a failure of VMAF's or VMAF v1's a minute old is not
// (stale_failure, gpu_vmaf.h), as it may pass now.
bool gpu_checks_ready(const GpuChecks& checks);
// Runs `checks` together under gpu_probes_token() and returns when every one has answered (a kept answer at once).
// A stale failure of VMAF's check, or VMAF v1's, is checked again.
void run_gpu_checks(const GpuChecks& checks);

}  // namespace vml
