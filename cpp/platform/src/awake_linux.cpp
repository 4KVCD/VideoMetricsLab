#include "vml/platform/machine.h"

#include <fcntl.h>
#include <systemd/sd-bus.h>
#include <unistd.h>

#include <memory>
#include <mutex>

namespace vml::platform {
namespace {

// logind releases the request when its last descriptor closes. The reply
// owns the descriptor read from the bus, so keep a separate copy for VML.
int inhibit_sleep() {
    sd_bus* connection = nullptr;
    if (sd_bus_open_system(&connection) < 0) return -1;
    const std::unique_ptr<sd_bus, decltype(&sd_bus_unref)> bus(connection, sd_bus_unref);
    if (sd_bus_set_method_call_timeout(connection, 250'000) < 0) return -1;
    sd_bus_message* message = nullptr;
    if (sd_bus_call_method(connection, "org.freedesktop.login1", "/org/freedesktop/login1",
                           "org.freedesktop.login1.Manager", "Inhibit", nullptr, &message, "ssss", "sleep",
                           "VideoMetricsLab", "Calculating video metrics", "block") < 0) return -1;
    const std::unique_ptr<sd_bus_message, decltype(&sd_bus_message_unref)> reply(message, sd_bus_message_unref);
    int descriptor = -1;
    if (sd_bus_message_read(message, "h", &descriptor) <= 0) return -1;
    return fcntl(descriptor, F_DUPFD_CLOEXEC, 3);
}

}  // namespace

bool keep_system_awake(bool awake) {
    static std::mutex mutex;
    static unsigned holds = 0;
    static int descriptor = -1;
    const std::lock_guard lock(mutex);
    if (awake) {
        if (!holds) {
            descriptor = inhibit_sleep();
            if (descriptor < 0) return false;
        }
        ++holds;
    } else {
        if (!holds) return false;
        if (!--holds) {
            close(descriptor);
            descriptor = -1;
        }
    }
    return true;
}

}  // namespace vml::platform
