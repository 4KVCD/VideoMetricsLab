// --notify: the run's notification as it ends, as the app's Settings >
// Notifications say (notifications.h): to the services on there, with its
// message, for the outcomes and run lengths it is on for. What happened is
// said on the progress lines; a notification never changes the exit code.
#pragma once

#include <string>
#include <vector>

#include "test_video.h"
#include "vml/notifications.h"
#include "vml/settings.h"

namespace vml::cli {

// A test video as the notification tells it: its name, how it ended (in the
// tables' words), and its metrics' statistics where it was scored, in the
// order `order` gives (Settings::metric_order), as the window's.
NotifiedVideo notified_video(const TestVideo& video, bool cancelled, const std::vector<std::string>& order = {});

// What sending said, a line each: a problem (shown with -q too) or not.
struct NotifyLine {
    bool problem = false;
    std::string text;
};

// Sends `run`'s notification as `settings` say (send_notification, through
// `post`: none for the network), made at `utc_timestamp` (ISO 8601):
// whether it was sent to each service, or why not (nothing asked for this
// run, no service on, keys that cannot be read here, the service's own
// answer). Keys and webhook URLs are never in it.
std::vector<NotifyLine> notify_run_end(const Settings& settings, const NotifiedRun& run,
                                       const std::string& utc_timestamp, const NotificationPost& post = nullptr);

}  // namespace vml::cli
