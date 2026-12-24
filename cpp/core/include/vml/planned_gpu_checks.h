// Pre-planning GPU probe batching so all required isolated checks run upfront
// in parallel before task planning begins.
#pragma once

#include <set>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/options.h"

namespace vml {

struct ChildWarmUp;  // isolated.h

// Set of GPU probes needed before planning a run (Vship builds, VMAF, VMAF v1,
// and integrated-GPU classification). Excludes DecodingCapabilities, which
// callers query directly.
struct GpuChecks {
    std::set<VshipBuild> vship;
    bool vmaf = false;
    bool v1 = false;
    bool structural = false;
    bool gpu_kind = false;  // small_integrated_gpu() check (needed for any GPU metric)
};
GpuChecks gpu_checks_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                         const PerceptualBackends& perceptual_backends);
// Merges `more` into `into` (for multi-video runs).
void add(GpuChecks& into, const GpuChecks& more);
// Merges child warm-up flags needed for `checks` into `into` (Vulkan driver for any GPU metric).
void add_child_warm_up(ChildWarmUp& into, const GpuChecks& checks);
// Returns true if every probe in `checks` already has a non-stale cached answer.
bool gpu_checks_ready(const GpuChecks& checks);
// Runs all probes in `checks` concurrently under gpu_probes_token() (re-probing
// stale VMAF / VMAF v1 failures).
void run_gpu_checks(const GpuChecks& checks);

}  // namespace vml
