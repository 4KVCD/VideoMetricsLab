// Lightweight HTTP client with no Qt dependency, used for notifications
// (send_notification) and update checks (update_check.h) without stalling the
// UI thread or process shutdown. Uses WinHTTP with system proxy settings on
// Windows, and system `curl` on macOS/Linux (passing config over a private file
// descriptor so URLs, headers, and tokens never appear on the command line, and
// honoring macOS system proxy settings).
#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vml::platform {

// Parameters for an HTTP POST (default) or GET (`get = true`) request.
struct HttpRequest {
    std::string url;
    std::string content_type;
    std::string body;
    // Additional HTTP headers beyond Content-Type (e.g. "Access-Token").
    std::vector<std::pair<std::string, std::string>> headers;
    // Allow plain http:// URLs (e.g. local-network webhooks); otherwise https:// only.
    bool plain_http = false;
    // User-Agent header (e.g. "VideoMetricsLab/2.7"); defaults to "VideoMetricsLab"
    // on Windows or curl's built-in User-Agent on POSIX when empty.
    std::string user_agent{};
    // Issue a GET instead of POST: omits body/Content-Type, enables compression,
    // and follows HTTPS-to-HTTPS redirects. Capped at 8 MB on Windows (time-limited on curl).
    bool get = false;
};

// HTTP response status (0 if no response arrived), body, and error details.
struct HttpResponse {
    int status = 0;
    std::string body;
    std::string error;
    bool refused_url = false;  // Rejected scheme (not https, or http when plain_http is false).
    bool stopped = false;      // Aborted because the caller's `stop` callback returned true.
};

// Sends `request` (POST never follows redirects), aborting after `timeout` or
// when `stop` returns true (polled every 100 ms).
HttpResponse http_send(const HttpRequest& request, std::chrono::seconds timeout = std::chrono::seconds(20),
                       const std::function<bool()>& stop = nullptr);

// Proxy configuration for curl (e.g. "http://host:port" or "socks5h://host:port");
// an empty `url` forces a direct connection (noproxy = "*").
struct CurlProxy {
    std::string url;
    std::string user;
    std::string password;
};

// Builds a `curl -K` config file for `request` with all values properly escaped
// and status code appended as the final output line. If `proxy` is set, overrides
// curl's environment proxy settings.
std::string curl_config(const HttpRequest& request, std::chrono::seconds timeout,
                        const std::optional<CurlProxy>& proxy = std::nullopt);

// Builds the curl argv reading config from file descriptor `config` (`/dev/fd/N`).
// Passes `-q` first (required by curl) to ignore ~/.curlrc so user settings like
// `insecure`, `location`, or `verbose` cannot affect security or leak tokens.
std::vector<std::string> curl_command(int config);

}  // namespace vml::platform
