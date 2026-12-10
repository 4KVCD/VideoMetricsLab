// The services a notification goes to (notifications.h): which are on, the request
// each takes, and what is sent for a run (plan_notification).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/notification_message.h"
#include "vml/notification_sending.h"

namespace vml {

struct Settings;

// The services a message can go to, by name as the window and the log show
// them, in the window's order.
const std::vector<std::string_view>& notification_services();

// Whether `service` is on in `settings`.
bool service_enabled(const Settings& settings, std::string_view service);

// Why `settings` send no message for a run.
enum class NotificationSkip {
    no_service,   // no service is on
    outcome_off,  // none for a run that ends so
    too_short,    // the run was shorter than the minutes asked for
};

// Why `settings` send no message for a run that ended so, after `seconds`;
// nothing where they send one. A service on without its keys is not a
// reason: plan_notification says it, so that the user learns of it.
std::optional<NotificationSkip> notification_skipped(const Settings& settings, RunOutcome outcome, double seconds);

// `text` cut to at most `limit` characters (code points), "…" ending it
// where it was cut.
std::string cut_to_characters(std::string_view text, std::size_t limit);

// The Pushover message: `user` key, application `token`, `priority` (-2 to
// 1). Pushover takes a title of up to 250 characters and a message of up to
// 1024, which must not be empty: longer ones are cut, an empty message is
// `title`, or the outcome.
NotificationRequest pushover_request(std::string_view user, std::string_view token, int priority,
                                     std::string_view title, std::string_view message, std::string_view fallback);

// Whether `url` is a Discord webhook's (https, on discord.com or
// discordapp.com, under /api/webhooks/): nothing is sent anywhere else.
bool is_discord_webhook(std::string_view url);

// Whether `url` is an http or https address with a host and nothing that
// could not be in one (a space, a line break): a server of the user's own
// (Gotify, ntfy, a webhook).
bool is_server_url(std::string_view url);

// Whether `url` is a Slack incoming webhook's (https, hooks.slack.com).
bool is_slack_webhook(std::string_view url);

// Whether `topic` is an ntfy topic's name: 1 to 64 of A-Z, a-z, 0-9, - and _.
bool is_ntfy_topic(std::string_view topic);

// Discord's own parts of a message, beyond its text.
struct DiscordOptions {
    // Whom it mentions ("<@&role ID>", "<@user ID>", "@here", "@everyone"),
    // where it mentions anyone: the mention is the message's content, and
    // only that mention notifies.
    std::string mention;
    // Sent without a push or a sound, where it mentions no one.
    bool silent = false;
    // Each test video as a field of its own: its name, then its line
    // (`video_line` filled in for it), with `message_without_videos` as the
    // embed's text, where the message lists the videos and they fit
    // Discord's limits (25 fields, 1024 characters a field, 6000 in all);
    // otherwise `message` as it is.
    const NotifiedRun* run = nullptr;
    std::string_view video_line;
    std::string_view message_without_videos;
};

// The Discord message to webhook `url`: an embed with `title` (up to 256
// characters) and `message` (up to 4096), coloured by `outcome`, `app` in
// its footer and `utc_timestamp` (ISO 8601) as its time, with `options`.
// Mentions in its text (@everyone, a file named so) notify no one.
NotificationRequest discord_request(std::string_view url, std::string_view title, std::string_view message,
                                    RunOutcome outcome, std::string_view app, std::string_view utc_timestamp,
                                    std::string_view fallback, const DiscordOptions& options = {});

// The Gotify message to the server at `server` (its address, with any path
// it is under), with the application's `token` and `priority` (0 to 10).
NotificationRequest gotify_request(std::string_view server, std::string_view token, int priority,
                                   std::string_view title, std::string_view message, std::string_view fallback);

// The ntfy message to `topic` on the server at `server`, with an access
// `token` where it has one, `priority` (1 to 5) and a tag (an emoji in the
// apps) for `outcome`. ntfy takes up to 4096 bytes: a longer message is cut.
NotificationRequest ntfy_request(std::string_view server, std::string_view topic, std::string_view token,
                                 int priority, RunOutcome outcome, std::string_view title, std::string_view message,
                                 std::string_view fallback);

// The Pushbullet note, with the access `token`, to the device `device` (its
// iden), or to every device for "".
NotificationRequest pushbullet_request(std::string_view token, std::string_view device, std::string_view title,
                                       std::string_view message, std::string_view fallback);

// The Slack message to incoming webhook `url`: `title` as a header (up to
// 150 characters) and `message` as plain text sections (3000 characters
// each), so nothing in it is read as Slack's markup.
NotificationRequest slack_request(std::string_view url, std::string_view title, std::string_view message,
                                  std::string_view fallback);

// The Telegram message from the bot with `token` to chat `chat` (an ID, or
// a public channel's @name): `title` in bold, then `message`, up to 4096
// characters, without a sound where `silent`.
NotificationRequest telegram_request(std::string_view token, std::string_view chat, bool silent,
                                     std::string_view title, std::string_view message, std::string_view fallback);

// The webhook message to `url`: the run as JSON, for a program to read
// (docs/USER_GUIDE.md, Notifications): the rendered `title` and `message`,
// how it ended (a key and the window's words), when (`utc_timestamp`), how
// long, the reference, and each test video's result and its metrics'
// statistics. `header` ("Name: value", or "") is sent with it.
NotificationRequest webhook_request(std::string_view url, std::string_view header, const NotifiedRun& run,
                                    std::string_view title, std::string_view message, std::string_view utc_timestamp);

// What to send for a run, by `settings`: a request to each service that is
// on (or only to `only`, a service's name, as Send test asks, on or not),
// and the services that could not be sent to, and why.
struct NotificationPlan {
    std::vector<NotificationRequest> requests;
    std::vector<std::string> unreadable;  // services whose keys cannot be read back here
    std::vector<std::string> incomplete;  // services missing a key, an address or a chat
    std::vector<std::string> bad_address; // services whose address (URL, topic, header) is not one they take
};
NotificationPlan plan_notification(const Settings& settings, const NotifiedRun& run, std::string_view utc_timestamp,
                                   std::string_view only = {});

}  // namespace vml
