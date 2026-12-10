// Notifications when a run ends (Settings > Notifications): the message,
// made from templates of fields, and the requests that send it to each
// service (Pushover, Discord, Gotify, ntfy, Pushbullet, Slack, Telegram, a
// webhook), and their sending (send_notification), the same for the window
// (notifier.h) and the command line (cli/notify.h). Everything but the
// sending is without the network, and the sending takes a stand-in for it,
// so that it can be tested.
#pragma once

#include "vml/notification_message.h"
#include "vml/notification_sending.h"
#include "vml/notification_services.h"
#include "vml/stored_secrets.h"
