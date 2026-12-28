#include "vml/notification_services.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "notification_parts.h"
#include "vml/notification_message.h"
#include "vml/notification_sending.h"
#include "vml/python_text.h"
#include "vml/settings.h"
#include "vml/stored_secrets.h"

namespace vml {

using namespace notification_parts;

namespace {

std::string percent_encoded(std::string_view text) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if ((byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || (byte >= '0' && byte <= '9') ||
            byte == '-' || byte == '_' || byte == '.' || byte == '~') {
            out += c;
        } else {
            out += '%';
            out += hex[byte >> 4];
            out += hex[byte & 15];
        }
    }
    return out;
}

std::string_view text_or(std::string_view text, std::string_view fallback) {
    return text.find_first_not_of(" \t\r\n") == std::string_view::npos ? fallback : text;
}

}  // namespace

std::string cut_to_characters(std::string_view text, std::size_t limit) {
    if (python_length(text) <= limit) {
        return std::string(text);
    }
    return limit > 0 ? first_characters(text, limit - 1) + "…" : std::string();
}

NotificationRequest pushover_request(std::string_view user, std::string_view token, int priority,
                                     std::string_view title, std::string_view message, std::string_view fallback) {
    const std::string cut_title = cut_to_characters(title, 250);
    const std::string cut_message = cut_to_characters(text_or(message, text_or(cut_title, fallback)), 1024);
    std::string body = "token=" + percent_encoded(token) + "&user=" + percent_encoded(user) +
                       "&message=" + percent_encoded(cut_message) +
                       "&priority=" + std::to_string(std::clamp(priority, -2, 1));
    if (!cut_title.empty()) {
        body += "&title=" + percent_encoded(cut_title);
    }
    NotificationRequest request{"Pushover", "https://api.pushover.net/1/messages.json",
                                "application/x-www-form-urlencoded", std::move(body)};
    for (const auto value : {token, user}) {
        if (value.empty()) continue;
        const auto encoded = percent_encoded(value);
        if (encoded != value) request.secrets.push_back(encoded);
        request.secrets.emplace_back(value);
    }
    return request;
}

bool is_discord_webhook(std::string_view url) {
    for (const std::string_view host :
         {"discord.com", "discordapp.com", "ptb.discord.com", "canary.discord.com"}) {
        const std::string start = "https://" + std::string(host) + "/api/webhooks/";
        if (url.size() > start.size() && url.substr(0, start.size()) == start) {
            return url.find_first_of(" \t\r\n") == std::string_view::npos;
        }
    }
    return false;
}

bool is_server_url(std::string_view url) {
    std::size_t host = 0;
    if (url.substr(0, 8) == "https://") {
        host = 8;
    } else if (url.substr(0, 7) == "http://") {
        host = 7;
    } else {
        return false;
    }
    const std::size_t end = url.find_first_of("/?#", host);
    return end != host && host < url.size() &&
           url.find_first_of(" \t\r\n\"<>\\") == std::string_view::npos;
}

bool is_slack_webhook(std::string_view url) {
    constexpr std::string_view start = "https://hooks.slack.com/";
    return url.size() > start.size() && url.substr(0, start.size()) == start &&
           url.find_first_of(" \t\r\n") == std::string_view::npos;
}

bool is_ntfy_topic(std::string_view topic) {
    return !topic.empty() && topic.size() <= 64 && std::all_of(topic.begin(), topic.end(), [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}

namespace {

// Serializes JSON replacing invalid UTF-8 bytes instead of throwing.
std::string dumped(const nlohmann::json& body) {
    return body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// Truncates UTF-8 `text` to at most `limit` bytes on a code-point boundary, appending "…" (3 bytes) if cut.
std::string cut_to_bytes(std::string_view text, std::size_t limit) {
    if (text.size() <= limit) {
        return std::string(text);
    }
    std::size_t at = limit >= 3 ? limit - 3 : 0;
    while (at > 0 && (static_cast<unsigned char>(text[at]) & 0xC0) == 0x80) {
        --at;
    }
    return std::string(text.substr(0, at)) + "…";
}

// Strips CR/LF so `text` is safe for an HTTP header name or value.
std::string one_line(std::string_view text) {
    std::string line(text);
    line.erase(std::remove_if(line.begin(), line.end(), [](char c) { return c == '\r' || c == '\n'; }), line.end());
    return line;
}

// Joins `server` (stripping trailing '/') with `path` (e.g. "/message").
std::string on_server(std::string_view server, std::string_view path) {
    std::string url(server);
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    return url + std::string(path);
}

std::string_view outcome_key(RunOutcome outcome) {
    return outcome == RunOutcome::finished                 ? "finished"
           : outcome == RunOutcome::finished_with_failures ? "finished_with_failures"
                                                           : "cancelled";
}

// Escapes <, >, and & for Telegram HTML parse mode.
std::string html_escaped(std::string_view text) {
    std::string out;
    for (const char c : text) {
        out += c == '<' ? "&lt;" : c == '>' ? "&gt;" : c == '&' ? "&amp;" : std::string(1, c);
    }
    return out;
}

// Builds Discord's `allowed_mentions` object permitting only the configured user, role, or @here/@everyone mention.
nlohmann::json allowed_mentions(std::string_view mention) {
    nlohmann::json allowed{{"parse", nlohmann::json::array()}};
    const auto digits = [](std::string_view id) {
        return !id.empty() && std::all_of(id.begin(), id.end(), [](char c) { return c >= '0' && c <= '9'; });
    };
    if (mention == "@here" || mention == "@everyone") {
        allowed["parse"] = nlohmann::json::array({"everyone"});
    } else if (mention.size() > 4 && mention.substr(0, 3) == "<@&" && mention.back() == '>' &&
               digits(mention.substr(3, mention.size() - 4))) {
        allowed["roles"] = nlohmann::json::array({std::string(mention.substr(3, mention.size() - 4))});
    } else if (mention.size() > 3 && mention.substr(0, 2) == "<@" && mention.back() == '>') {
        std::string_view id = mention.substr(2, mention.size() - 3);
        if (!id.empty() && id.front() == '!') {
            id.remove_prefix(1);
        }
        if (digits(id)) {
            allowed["users"] = nlohmann::json::array({std::string(id)});
        }
    }
    return allowed;
}

// Builds per-video Discord embed fields when <= 25 videos and within Discord's 1024/6000 character limits.
std::optional<nlohmann::json> video_fields(const DiscordOptions& options, std::size_t used) {
    if (options.run == nullptr || options.run->videos.empty() || options.run->videos.size() > 25) {
        return std::nullopt;
    }
    nlohmann::json fields = nlohmann::json::array();
    std::size_t total = used;
    for (const NotifiedVideo& video : options.run->videos) {
        std::string line = render_notification(options.video_line, *options.run, options.video_line, &video);
        // Strip leading video name since it is already the embed field title.
        if (line == video.name) {
            line.clear();
        } else if (line.size() > video.name.size() && line.compare(0, video.name.size(), video.name) == 0 &&
                   line[video.name.size()] == '\n') {
            line.erase(0, video.name.size() + 1);
        }
        const std::string name = cut_to_characters(video.name, 256);
        if (text_or(line, "").empty()) {
            line = video.result.empty() ? std::string("-") : video.result;
        }
        if (python_length(line) > 1024) {
            return std::nullopt;
        }
        total += python_length(name) + python_length(line);
        if (total > 6000) {
            return std::nullopt;
        }
        fields.push_back({{"name", name}, {"value", line}, {"inline", false}});
    }
    return fields;
}

}  // namespace

NotificationRequest discord_request(std::string_view url, std::string_view title, std::string_view message,
                                    RunOutcome outcome, std::string_view app, std::string_view utc_timestamp,
                                    std::string_view fallback, const DiscordOptions& options) {
    const int colour = outcome == RunOutcome::finished                 ? 0x2ECC71
                       : outcome == RunOutcome::finished_with_failures ? 0xE67E22
                                                                       : 0x95A5A6;
    nlohmann::json embed{{"color", colour}};
    const std::string cut_title = cut_to_characters(title, 256);
    const std::string footer = cut_to_characters(app, 2048);
    std::size_t used = python_length(cut_title) + python_length(footer);
    // Render per-video embed fields when the template includes {videos} and they fit Discord's limits.
    std::optional<nlohmann::json> fields;
    std::string text(message);
    if (options.run != nullptr && options.message_without_videos != message) {
        const std::string without = cut_to_characters(options.message_without_videos, 4096);
        if ((fields = video_fields(options, used + python_length(without)))) {
            text = without;
        }
    }
    const std::string cut_message = cut_to_characters(text, 4096);
    if (!cut_title.empty()) {
        embed["title"] = cut_title;
    }
    if (text_or(cut_message, "").empty() && cut_title.empty() && !fields) {
        embed["title"] = cut_to_characters(fallback, 256);
    } else if (!text_or(cut_message, "").empty()) {
        embed["description"] = cut_message;
    }
    if (fields) {
        embed["fields"] = *fields;
    }
    if (!footer.empty()) {
        embed["footer"] = {{"text", footer}};
    }
    if (!utc_timestamp.empty()) {
        embed["timestamp"] = std::string(utc_timestamp);
    }
    nlohmann::json body{{"embeds", nlohmann::json::array({embed})},
                        {"allowed_mentions", allowed_mentions(options.mention)}};
    if (!options.mention.empty()) {
        body["content"] = cut_to_characters(options.mention, 2000);
    } else if (options.silent) {
        body["flags"] = 1 << 12;  // SUPPRESS_NOTIFICATIONS
    }
    // Discord requires a DiscordBot-formatted User-Agent header.
    const std::size_t space = app.rfind(' ');
    const std::string version = space == std::string_view::npos ? std::string("1") : std::string(app.substr(space + 1));
    NotificationRequest request{"Discord", std::string(url), "application/json", dumped(body)};
    request.headers = {{"User-Agent", "DiscordBot (https://github.com/4KVCD/VideoMetricsLab, " + version + ")"}};
    return request;
}

NotificationRequest gotify_request(std::string_view server, std::string_view token, int priority,
                                   std::string_view title, std::string_view message, std::string_view fallback) {
    const std::string cut_title = cut_to_characters(title, 250);
    const nlohmann::json body{{"title", std::string(text_or(cut_title, fallback))},
                              {"message", std::string(text_or(message, text_or(cut_title, fallback)))},
                              {"priority", std::clamp(priority, 0, 10)}};
    NotificationRequest request{"Gotify", on_server(server, "/message"), "application/json", dumped(body)};
    request.headers = {{"X-Gotify-Key", one_line(token)}};
    request.plain_http = true;
    request.secrets = {std::string(token)};
    return request;
}

NotificationRequest ntfy_request(std::string_view server, std::string_view topic, std::string_view token,
                                 int priority, RunOutcome outcome, std::string_view title, std::string_view message,
                                 std::string_view fallback) {
    const std::string_view tag = outcome == RunOutcome::finished                 ? "white_check_mark"
                                 : outcome == RunOutcome::finished_with_failures ? "warning"
                                                                                 : "no_entry_sign";
    nlohmann::json body{{"topic", std::string(topic)},
                        {"message", cut_to_bytes(text_or(message, text_or(title, fallback)), 4096)},
                        {"priority", std::clamp(priority, 1, 5)},
                        {"tags", nlohmann::json::array({std::string(tag)})}};
    if (const std::string cut_title = cut_to_characters(title, 250); !text_or(cut_title, "").empty()) {
        body["title"] = cut_title;
    }
    // Publish JSON to server root with `topic` inside the JSON body.
    NotificationRequest request{"ntfy", on_server(server, "/"), "application/json", dumped(body)};
    if (!token.empty()) {
        request.headers = {{"Authorization", "Bearer " + one_line(token)}};
        request.secrets.emplace_back(token);
    }
    if (!topic.empty()) request.secrets.emplace_back(topic);
    request.plain_http = true;  // Topic stays in the JSON body rather than URL path.
    return request;
}

NotificationRequest pushbullet_request(std::string_view token, std::string_view device, std::string_view title,
                                       std::string_view message, std::string_view fallback) {
    const std::string cut_title = cut_to_characters(title, 250);
    nlohmann::json body{{"type", "note"},
                        {"title", std::string(text_or(cut_title, fallback))},
                        {"body", std::string(text_or(message, text_or(cut_title, fallback)))}};
    if (!device.empty()) {
        body["device_iden"] = std::string(device);
    }
    NotificationRequest request{"Pushbullet", "https://api.pushbullet.com/v2/pushes", "application/json",
                                dumped(body)};
    request.headers = {{"Access-Token", one_line(token)}};
    request.secrets = {std::string(token)};
    return request;
}

NotificationRequest slack_request(std::string_view url, std::string_view title, std::string_view message,
                                  std::string_view fallback) {
    const std::string heading = cut_to_characters(text_or(title, fallback), 150);
    nlohmann::json blocks = nlohmann::json::array();
    blocks.push_back({{"type", "header"}, {"text", {{"type", "plain_text"}, {"text", heading}}}});
    // Use plain_text blocks (avoiding mrkdwn interpretation), chunked at Slack's 3000-char limit (max 10 sections).
    std::string rest(text_or(message, ""));
    for (int section = 0; !rest.empty() && section < 10; ++section) {
        // Truncate the 10th section with "…" if overflow remains; slice earlier sections cleanly at 3000 chars.
        const std::string part = section == 9 ? cut_to_characters(rest, 3000) : first_characters(rest, 3000);
        rest.erase(0, section == 9 ? rest.size() : part.size());
        blocks.push_back({{"type", "section"}, {"text", {{"type", "plain_text"}, {"text", part}}}});
    }
    // Fallback text for push notifications and screen readers.
    const nlohmann::json body{{"text", heading}, {"blocks", blocks}};
    return {"Slack", std::string(url), "application/json", dumped(body)};
}

NotificationRequest telegram_request(std::string_view token, std::string_view chat, bool silent,
                                     std::string_view title, std::string_view message, std::string_view fallback) {
    // Telegram enforces a 4096-character limit on rendered text (title + '\n' + message).
    const std::string cut_title = cut_to_characters(text_or(title, ""), 256);
    const std::size_t room = 4096 - python_length(cut_title) - 1;
    const std::string cut_message = cut_to_characters(text_or(message, ""), room);
    std::string text;
    if (!cut_title.empty()) {
        text = "<b>" + html_escaped(cut_title) + "</b>";
    }
    if (!cut_message.empty()) {
        text += (text.empty() ? "" : "\n") + html_escaped(cut_message);
    }
    if (text.empty()) {
        text = html_escaped(cut_to_characters(fallback, 4096));
    }
    nlohmann::json body{{"chat_id", std::string(chat)}, {"text", text}, {"parse_mode", "HTML"},
                        {"link_preview_options", {{"is_disabled", true}}}};
    if (silent) {
        body["disable_notification"] = true;
    }
    NotificationRequest request{"Telegram", "https://api.telegram.org/bot" + std::string(token) + "/sendMessage",
                                "application/json", dumped(body)};
    request.secrets = {std::string(token)};  // Also redacted from URL path by without_secret_url().
    return request;
}

NotificationRequest webhook_request(std::string_view url, std::string_view header, const NotifiedRun& run,
                                    std::string_view title, std::string_view message, std::string_view utc_timestamp) {
    nlohmann::json videos = nlohmann::json::array();
    for (const NotifiedVideo& video : run.videos) {
        nlohmann::json metrics = nlohmann::json::object();
        for (const auto& [key, stats] : video.metrics) {
            nlohmann::json values = nlohmann::json::object();
            for (const std::string_view name : notification_statistics()) {
                const std::optional<double> value = statistic(stats, name);
                values[std::string(name)] =
                    value && std::isfinite(*value) ? nlohmann::json(*value) : nlohmann::json(nullptr);
            }
            metrics[key] = values;
        }
        videos.push_back({{"name", video.name},
                          {"result", video.result},
                          {"scored", video.scored},
                          {"failed", video.failed},
                          {"frames", video.frames},
                          {"metrics", metrics}});
    }
    const nlohmann::json body{{"event", "run_ended"},
                              {"app", run.app},
                              {"outcome", std::string(outcome_key(run.outcome))},
                              {"outcome_text", run.outcome_text},
                              {"title", std::string(title)},
                              {"message", std::string(message)},
                              {"finished_at", std::string(utc_timestamp)},
                              {"duration_seconds", std::llround(std::max(0.0, run.seconds))},
                              {"reference", run.reference},
                              {"videos", videos}};
    NotificationRequest request{"Webhook", std::string(url), "application/json", dumped(body)};
    request.plain_http = true;
    if (const std::size_t colon = header.find(':'); colon != std::string_view::npos) {
        std::string name = one_line(header.substr(0, colon));
        std::string value = one_line(header.substr(colon + 1));
        name.erase(0, name.find_first_not_of(" \t"));
        name.erase(name.find_last_not_of(" \t") + 1);
        value.erase(0, value.find_first_not_of(" \t"));
        request.headers = {{name, value}};
        // Arbitrary webhook headers often carry ordinary values like "1".
        // Keep their prior key-length rule separate from actual service credentials.
        if (value.size() >= 6) {
            request.secrets = {value};
        }
    }
    return request;
}

namespace {

// Rendered notification content passed to each service planner below.
struct Message {
    const Settings& settings;
    const NotifiedRun& run;
    std::string title;
    std::string text;
    std::string_view utc_timestamp;
    const std::string& fallback() const { return run.outcome_text; }
};

// Reason a configured notification service cannot be dispatched.
enum class Unsendable { unreadable, incomplete, bad_address };
using Planned = std::variant<NotificationRequest, Unsendable>;

// Decrypts the requested secret fields from `settings`, returning nullopt if any cannot be read.
std::optional<std::vector<std::string>> keys_of(const Settings& settings,
                                                std::initializer_list<std::string Settings::*> stored) {
    std::vector<std::string> keys;
    for (std::string Settings::* const one : stored) {
        std::optional<std::string> key = secret_of(settings.*one);
        if (!key) {
            return std::nullopt;
        }
        keys.push_back(std::move(*key));
    }
    return keys;
}

Planned plan_pushover(const Message& message) {
    const Settings& settings = message.settings;
    const auto keys = keys_of(settings, {&Settings::pushover_user, &Settings::pushover_token});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& user = (*keys)[0];
    const std::string& token = (*keys)[1];
    if (user.empty() || token.empty()) {
        return Unsendable::incomplete;
    }
    return pushover_request(user, token, settings.pushover_priority, message.title, message.text, message.fallback());
}

// Renders the notification message with {videos} stripped and extra blank lines collapsed (for Discord embed fields).
std::string without_videos(const Settings& settings, const NotifiedRun& run) {
    std::string without(settings.notify_message);
    for (std::size_t at = without.find("{videos}"); at != std::string::npos; at = without.find("{videos}")) {
        without.erase(at, 8);
    }
    std::string shown = render_notification(without, run, settings.notify_video_line);
    while (shown.find("\n\n\n") != std::string::npos) {
        shown.replace(shown.find("\n\n\n"), 3, "\n\n");
    }
    shown.erase(shown.find_last_not_of(" \t\r\n") + 1);
    return shown;
}

Planned plan_discord(const Message& message) {
    const Settings& settings = message.settings;
    const NotifiedRun& run = message.run;
    const auto keys = keys_of(settings, {&Settings::discord_webhook});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& webhook = (*keys)[0];
    if (webhook.empty()) {
        return Unsendable::incomplete;
    }
    if (!is_discord_webhook(webhook)) {
        return Unsendable::bad_address;
    }
    DiscordOptions options;
    const bool problem = run.outcome != RunOutcome::finished;
    if (settings.discord_mention_when == "always" || (settings.discord_mention_when == "problems" && problem)) {
        options.mention = settings.discord_mention;
    }
    options.silent = settings.discord_silent;
    options.video_line = settings.notify_video_line;
    const std::string shown = without_videos(settings, run);
    options.message_without_videos = shown;
    if (settings.notify_message.find("{videos}") != std::string::npos) {
        options.run = &run;  // Only emit embed fields when the template actually includes {videos}.
    }
    return discord_request(webhook, message.title, message.text, run.outcome, run.app, message.utc_timestamp,
                           message.fallback(), options);
}

Planned plan_gotify(const Message& message) {
    const Settings& settings = message.settings;
    const auto keys = keys_of(settings, {&Settings::gotify_token});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& token = (*keys)[0];
    if (token.empty() || settings.gotify_url.empty()) {
        return Unsendable::incomplete;
    }
    if (!is_server_url(settings.gotify_url)) {
        return Unsendable::bad_address;
    }
    return gotify_request(settings.gotify_url, token, settings.gotify_priority, message.title, message.text,
                          message.fallback());
}

Planned plan_ntfy(const Message& message) {
    const Settings& settings = message.settings;
    const auto keys = keys_of(settings, {&Settings::ntfy_topic, &Settings::ntfy_token});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& topic = (*keys)[0];
    const std::string& token = (*keys)[1];
    if (topic.empty() || settings.ntfy_url.empty()) {
        return Unsendable::incomplete;
    }
    if (!is_server_url(settings.ntfy_url) || !is_ntfy_topic(topic)) {
        return Unsendable::bad_address;
    }
    return ntfy_request(settings.ntfy_url, topic, token, settings.ntfy_priority, message.run.outcome, message.title,
                        message.text, message.fallback());
}

Planned plan_pushbullet(const Message& message) {
    const auto keys = keys_of(message.settings, {&Settings::pushbullet_token});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& token = (*keys)[0];
    if (token.empty()) {
        return Unsendable::incomplete;
    }
    return pushbullet_request(token, message.settings.pushbullet_device, message.title, message.text,
                              message.fallback());
}

Planned plan_slack(const Message& message) {
    const auto keys = keys_of(message.settings, {&Settings::slack_webhook});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& webhook = (*keys)[0];
    if (webhook.empty()) {
        return Unsendable::incomplete;
    }
    if (!is_slack_webhook(webhook)) {
        return Unsendable::bad_address;
    }
    return slack_request(webhook, message.title, message.text, message.fallback());
}

Planned plan_telegram(const Message& message) {
    const Settings& settings = message.settings;
    const auto keys = keys_of(settings, {&Settings::telegram_token});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& token = (*keys)[0];
    if (token.empty() || settings.telegram_chat.empty()) {
        return Unsendable::incomplete;
    }
    if (token.find_first_of("/?# \t\r\n") != std::string::npos) {
        return Unsendable::bad_address;  // Reject characters that would alter the Telegram Bot API URL path.
    }
    return telegram_request(token, settings.telegram_chat, settings.telegram_silent, message.title, message.text,
                            message.fallback());
}

Planned plan_webhook(const Message& message) {
    const auto keys = keys_of(message.settings, {&Settings::webhook_url, &Settings::webhook_header});
    if (!keys) {
        return Unsendable::unreadable;
    }
    const std::string& url = (*keys)[0];
    const std::string& header = (*keys)[1];
    if (url.empty()) {
        return Unsendable::incomplete;
    }
    const std::size_t colon = header.find(':');
    const bool header_named = colon != std::string::npos && header.find_first_not_of(" \t") != colon;
    if (!is_server_url(url) || (!header.empty() && !header_named)) {
        return Unsendable::bad_address;
    }
    return webhook_request(url, header, message.run, message.title, message.text, message.utc_timestamp);
}

// Registered notification services in UI order. Adding a service requires an entry here,
// settings fields (settings.h/settings.cpp), and a UI page in app/settings_notifications.cpp.
struct Service {
    std::string_view name;  // Display and log name.
    bool Settings::*enabled;
    Planned (*plan)(const Message& message);
};
constexpr Service services[] = {
    {"Pushover", &Settings::pushover_enabled, plan_pushover},
    {"Discord", &Settings::discord_enabled, plan_discord},
    {"Gotify", &Settings::gotify_enabled, plan_gotify},
    {"ntfy", &Settings::ntfy_enabled, plan_ntfy},
    {"Pushbullet", &Settings::pushbullet_enabled, plan_pushbullet},
    {"Slack", &Settings::slack_enabled, plan_slack},
    {"Telegram", &Settings::telegram_enabled, plan_telegram},
    {"Webhook", &Settings::webhook_enabled, plan_webhook},
};

}  // namespace

const std::vector<std::string_view>& notification_services() {
    static const std::vector<std::string_view> names = [] {
        std::vector<std::string_view> list;
        for (const Service& service : services) {
            list.push_back(service.name);
        }
        return list;
    }();
    return names;
}

bool service_enabled(const Settings& settings, std::string_view service) {
    const auto* const found = std::ranges::find(services, service, &Service::name);
    return found != std::end(services) && settings.*found->enabled;
}

std::optional<NotificationSkip> notification_skipped(const Settings& settings, RunOutcome outcome, double seconds) {
    if (std::none_of(notification_services().begin(), notification_services().end(),
                     [&settings](std::string_view name) { return service_enabled(settings, name); })) {
        return NotificationSkip::no_service;
    }
    const bool wanted = outcome == RunOutcome::finished                 ? settings.notify_finished
                        : outcome == RunOutcome::finished_with_failures ? settings.notify_with_failures
                                                                        : settings.notify_cancelled;
    if (!wanted) {
        return NotificationSkip::outcome_off;
    }
    if (seconds < settings.notify_min_minutes * 60.0) {
        return NotificationSkip::too_short;
    }
    return std::nullopt;
}

NotificationPlan plan_notification(const Settings& settings, const NotifiedRun& run, std::string_view utc_timestamp,
                                   std::string_view only) {
    const Message message{settings, run, render_notification(settings.notify_title, run, settings.notify_video_line),
                          render_notification(settings.notify_message, run, settings.notify_video_line),
                          utc_timestamp};
    NotificationPlan plan;
    for (const Service& service : services) {
        if (only.empty() ? !(settings.*service.enabled) : only != service.name) {
            continue;
        }
        Planned planned = service.plan(message);
        if (auto* const request = std::get_if<NotificationRequest>(&planned)) {
            plan.requests.push_back(std::move(*request));
            continue;
        }
        const Unsendable why = std::get<Unsendable>(planned);
        (why == Unsendable::unreadable   ? plan.unreadable
         : why == Unsendable::incomplete ? plan.incomplete
                                         : plan.bad_address)
            .emplace_back(service.name);
    }
    return plan;
}

}  // namespace vml
