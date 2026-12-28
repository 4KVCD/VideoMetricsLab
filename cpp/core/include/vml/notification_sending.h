// HTTP delivery and secret redaction for notification requests (supports an
// injectable transport callback for unit testing).
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/platform/http.h"

namespace vml {

// Outbound HTTP notification payload and secret redaction metadata.
struct NotificationRequest {
    std::string service;  // service name from notification_services() (for logs)
    std::string url;
    std::string content_type;
    std::string body;
    // Extra HTTP headers beyond Content-Type (e.g., auth tokens).
    std::vector<std::pair<std::string, std::string>> headers{};
    // Allows plain `http://` for self-hosted LAN servers (otherwise HTTPS only).
    bool plain_http = false;
    // Non-URL secrets (e.g., header tokens) redacted from error output by without_secrets().
    std::vector<std::string> secrets{};
};

// Redacts `request.url`, its path, and any `request.secrets` from
// `text`, replacing them with `request.service`.
std::string without_secrets(std::string text, const NotificationRequest& request);

// Extracts a concise error message from a service's HTTP error response body
// (Pushover, Telegram, Gotify, ntfy, Pushbullet, Discord, or first-line fallback).
std::string service_answer(std::string_view body, const NotificationRequest& request = {});

// Parses retry delay in seconds from an HTTP 429 response (e.g., Discord's
// `retry_after`), or std::nullopt.
std::optional<double> retry_after(int status, std::string_view body);

// Delivery outcome for a single NotificationRequest.
struct NotificationAnswer {
    bool sent = false;
    bool refused_url = false;  // URL scheme disallowed (non-HTTPS when plain_http is false)
    bool stopped = false;      // cancelled via `stop`
    // Redacted error message (OS error or "HTTP <code>: <service_answer>").
    std::string error;
};

// Injectable HTTP sender (defaults to platform::http_send).
using NotificationPost =
    std::function<platform::HttpResponse(const platform::HttpRequest&, const std::function<bool()>& stop)>;

// Sends `request` with `User-Agent: VideoMetricsLab/<version>`, retrying once
// after up to 5 s on HTTP 429 `retry_after`. Polls `stop` every 100 ms.
NotificationAnswer send_notification(const NotificationRequest& request, const std::function<bool()>& stop = nullptr,
                                     const NotificationPost& post = nullptr);

// Redacts `url` and its path (with or without query string) from `text`,
// replacing occurrences with `name`.
std::string without_secret_url(std::string text, const std::string& url, const std::string& name);

}  // namespace vml
