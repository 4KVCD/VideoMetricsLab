#include "vml/planned_gpu_checks.h"

#include <algorithm>
#include <future>
#include <string>
#include <vector>

#include "job_parts.h"
#include "task_plan_parts.h"
#include "vml/device.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/isolated.h"
#include "vml/options.h"
#include "vml/task_plan.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml {

using namespace job_parts;

GpuChecks gpu_checks_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                         const PerceptualBackends& perceptual_backends) {
    GpuChecks checks;
    if (perceptual_on_vship(metric_keys, perceptual_backends) || std::ranges::any_of(metric_keys, is_vship_only)) {
        checks.vship.insert(options.vship_build);
    }
    checks.vmaf = (options.vmaf_on_gpu && (contains(metric_keys, "vmaf") || contains(metric_keys, "vmaf_neg"))) ||
                  plan_asks_vulkan_engine(options, metric_keys);
    checks.v1 = options.vmaf_on_gpu && (contains(metric_keys, "vmaf_v1") ||
                                        (speed_checked_apart && contains(metric_keys, "vmaf_hdr")));
    checks.gpu_kind = !checks.vship.empty() || checks.vmaf || checks.v1;
    return checks;
}

void add(GpuChecks& into, const GpuChecks& more) {
    into.vship.insert(more.vship.begin(), more.vship.end());
    into.vmaf = into.vmaf || more.vmaf;
    into.v1 = into.v1 || more.v1;
    into.gpu_kind = into.gpu_kind || more.gpu_kind;
}

void add_child_warm_up(ChildWarmUp& into, const GpuChecks& checks) { into.vulkan = into.vulkan || checks.gpu_kind; }

bool gpu_checks_ready(const GpuChecks& checks) {
    return std::all_of(checks.vship.begin(), checks.vship.end(), vship_probe_ready) &&
           (!checks.vmaf || gpu_vmaf_probe_ready()) && (!checks.v1 || v1_probe_ready()) &&
           (!checks.gpu_kind || small_integrated_gpu_ready());
}

void run_gpu_checks(const GpuChecks& checks) {
    // One thread per kind of check, so that the run waits for the longest rather than their sum; the futures'
    // ends wait for every one. The Vship builds share one, in their order: a process that probes without a child
    // can load only one Vship build, and the first in the order is the one a run uses by default.
    std::vector<std::future<void>> running;
    if (!checks.vship.empty()) {
        running.push_back(std::async(std::launch::async, [builds = checks.vship] {
            for (const VshipBuild build : builds) {
                detect_vship_device(build, gpu_probes_token());
            }
        }));
    }
    if (checks.vmaf) {
        running.push_back(std::async(std::launch::async, [] {
            forget_failed_gpu_vmaf_probe();
            gpu_vmaf_backend(gpu_probes_token());
        }));
    }
    if (checks.v1) {
        running.push_back(std::async(std::launch::async, [] {
            forget_failed_v1_probe();
            v1_available(gpu_probes_token());
        }));
    }
    if (checks.gpu_kind) {
        running.push_back(std::async(std::launch::async, [] { small_integrated_gpu(gpu_probes_token()); }));
    }
    for (std::future<void>& check : running) {
        check.get();
    }
}

}  // namespace vml
