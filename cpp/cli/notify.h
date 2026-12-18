// Run-completion notifications (`--notify`), using Settings > Notifications
// (notifications.h). Status is logged on progress lines and never alters exit code.
#pragma once

#include <string>
#include <vector>

#include "test_video.h"
#include "vml/notifications.h"
#include "vml/settings.h"

namespace vml::cli {

// Converts a TestVideo into a NotifiedVideo summary with metrics ordered per `order`.
NotifiedVideo notified_video(const TestVideo& video, bool cancelled, const std::vector<std::string>& order = {});

// One status/warning line produced while sending notifications (`problem` lines print even with -q).
struct NotifyLine {
    bool problem = false;
    std::string text;
};

// Sends run-end notifications according to `settings` (using `post` for testing,
// or real HTTP when nullptr) with ISO 8601 `utc_timestamp`. Returns per-service
// status lines without ever exposing API keys or webhook URLs.
std::vector<NotifyLine> notify_run_end(const Settings& settings, const NotifiedRun& run,
                                       const std::string& utc_timestamp, const NotificationPost& post = nullptr);

}  // namespace vml::cli
