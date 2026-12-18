// Notification service definitions, request builders, and dispatch planning.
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

// Supported notification service names in UI display order.
const std::vector<std::string_view>& notification_services();

// Returns true if `service` is enabled in `settings`.
bool service_enabled(const Settings& settings, std::string_view service);

// Reason a run's notification is skipped before planning requests.
enum class NotificationSkip {
    no_service,   // no notification service is enabled
    outcome_off,  // notifications are disabled for this RunOutcome
    too_short,    // run duration fell below the minimum threshold
};

// Checks whether notifications should be skipped for (`outcome`, `seconds`),
// returning std::nullopt if eligible (missing credentials are reported by plan_notification()).
std::optional<NotificationSkip> notification_skipped(const Settings& settings, RunOutcome outcome, double seconds);

// Truncates UTF-8 `text` to at most `limit` code points, appending "…" if cut.
std::string cut_to_characters(std::string_view text, std::size_t limit);

// Builds a Pushover request (priority -2..1; title <= 250, message <= 1024 chars).
NotificationRequest pushover_request(std::string_view user, std::string_view token, int priority,
                                     std::string_view title, std::string_view message, std::string_view fallback);

// URL/topic validators for Discord, self-hosted HTTP(S) servers, Slack, and ntfy.
bool is_discord_webhook(std::string_view url);
bool is_server_url(std::string_view url);
bool is_slack_webhook(std::string_view url);
bool is_ntfy_topic(std::string_view topic);

// Discord-specific formatting options beyond title/message.
struct DiscordOptions {
    // Explicit mention placed in message content (`<@&id>`, `<@id>`, `@here`, `@everyone`).
    std::string mention;
    // Suppresses push/sound notifications when `mention` is empty.
    bool silent = false;
    // When set and within Discord embed limits (<=25 fields, <=1024/field,
    // <=6000 total), renders each video as its own embed field.
    const NotifiedRun* run = nullptr;
    std::string_view video_line;
    std::string_view message_without_videos;
};

// Builds a Discord webhook embed request (disables accidental pings in body text).
NotificationRequest discord_request(std::string_view url, std::string_view title, std::string_view message,
                                    RunOutcome outcome, std::string_view app, std::string_view utc_timestamp,
                                    std::string_view fallback, const DiscordOptions& options = {});

// Builds a Gotify request (priority 0..10).
NotificationRequest gotify_request(std::string_view server, std::string_view token, int priority,
                                   std::string_view title, std::string_view message, std::string_view fallback);

// Builds an ntfy request (priority 1..5, outcome emoji tag, body capped at 4096 bytes).
NotificationRequest ntfy_request(std::string_view server, std::string_view topic, std::string_view token,
                                 int priority, RunOutcome outcome, std::string_view title, std::string_view message,
                                 std::string_view fallback);

// Builds a Pushbullet note request (`device` = iden, or "" for all devices).
NotificationRequest pushbullet_request(std::string_view token, std::string_view device, std::string_view title,
                                       std::string_view message, std::string_view fallback);

// Builds a Slack Block Kit webhook request (plain-text sections to avoid mrkdwn injection).
NotificationRequest slack_request(std::string_view url, std::string_view title, std::string_view message,
                                  std::string_view fallback);

// Builds a Telegram Bot API request (bold title + message <= 4096 chars).
NotificationRequest telegram_request(std::string_view token, std::string_view chat, bool silent,
                                     std::string_view title, std::string_view message, std::string_view fallback);

// Builds a JSON webhook request containing rendered text and structured run/video stats.
NotificationRequest webhook_request(std::string_view url, std::string_view header, const NotifiedRun& run,
                                    std::string_view title, std::string_view message, std::string_view utc_timestamp);

// Planned notification requests plus any enabled services that could not be built.
struct NotificationPlan {
    std::vector<NotificationRequest> requests;
    std::vector<std::string> unreadable;   // stored credentials could not be decrypted
    std::vector<std::string> incomplete;   // missing required key, URL, or chat ID
    std::vector<std::string> bad_address;  // invalid URL, topic, or header syntax
};
// Builds requests for all enabled services (or only `only` for "Send test").
NotificationPlan plan_notification(const Settings& settings, const NotifiedRun& run, std::string_view utc_timestamp,
                                   std::string_view only = {});

}  // namespace vml
