// The threads a display driver runs in this process. Windows only.
#pragma once

namespace vml::platform {

// Gives normal priority to the threads a display driver runs in this process
// below it, for good: how many there were. Never raises a thread above normal,
// nor one that did not begin in a driver's file (the app's own, Qt's).
//
// NVIDIA's Direct3D driver starts 24 of them with a device, at the lowest
// priority there is. While other programs keep every core busy (an encode, a
// build), Windows does not let such a thread run, and one that is needed holds
// up every thread of this process that starts or ends: closing a playback took
// 19 s and more, and so did whatever else the window waited for.
int raise_driver_threads();

}  // namespace vml::platform
