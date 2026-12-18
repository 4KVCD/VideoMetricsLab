// Priority adjustment for GPU display driver threads in this process (Windows only).
#pragma once

namespace vml::platform {

// Raises any below-normal-priority thread in this process whose start address
// lies inside a Windows display driver to normal priority, returning the count
// raised. Never raises threads above normal or touches app/Qt threads.
//
// NVIDIA's D3D11 driver spawns ~24 worker threads per device at the lowest
// priority. Under heavy CPU load (encoding or building), Windows starves those
// threads, stalling thread creation/exit and D3D11 teardown (closing playback
// could block for 19+ seconds).
int raise_driver_threads();

}  // namespace vml::platform
