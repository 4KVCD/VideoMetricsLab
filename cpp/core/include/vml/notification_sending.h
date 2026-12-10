// A notification's request sent (notifications.h), and what is told of one that was
// not, its keys taken out. A stand-in for the network can be given, for the tests.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/platform/http.h"

namespace vml {

// A request to send: where, and what.
struct NotificationRequest {
    std::string service;  // as notification_services names it, for the log
    std::string url;
    std::string content_type;
    std::string body;
    // Headers besides Content-Type, by name and value (a token sent in one).
    std::vector<std::pair<std::string, std::string>> headers{};
    // Whether an http:// URL is sent to: a server of the user's own, on
    // their network. Otherwise https only.
    bool plain_http = false;
    // The keys in it that are not in its URL (a header's token), taken out
    // of any error text shown with without_secrets.
    std::vector<std::string> secrets{};
};

// `text` (an error's, or what a service answered) with the request's keys
// taken out: its URL and its path (without_secret_url) and its secrets of 6
// characters or more (a shorter one would be found inside other words),
// each replaced by the service's name.
std::string without_secrets(std::string text, const NotificationRequest& request);

// What a service said about a message it refused, from its answer's body:
// Pushover's "errors", Telegram's "description", Gotify's and ntfy's
// "error", Pushbullet's error's "message", Discord's "message", else the
// start of the answer on one line.
std::string service_answer(std::string_view body);

// The seconds a service asks to wait before sending again, for a 429
// answer that says so (Discord's "retry_after"); nothing otherwise.
std::optional<double> retry_after(int status, std::string_view body);

// How sending one request went.
struct NotificationAnswer {
    bool sent = false;
    bool refused_url = false;  // not an address it may be sent to (https; http for a server of the user's own)
    bool stopped = false;      // ended because `stop` said so
    // Why it was not sent, in English (the system's words, or "HTTP 400: "
    // and the service's answer), its keys taken out (without_secrets).
    std::string error;
};

// Sends a request: platform::http_post, or a stand-in for the tests.
using NotificationPost =
    std::function<platform::HttpResponse(const platform::HttpRequest&, const std::function<bool()>& stop)>;

// Sends `request` through `post` (none: platform::http_post), with
// "VideoMetricsLab/<version>" as its User-Agent. A service that asks to wait
// up to 5 seconds before sending again (retry_after) gets it once more after
// that wait. `stop` (asked every 100 ms) ends it, the wait too: the window's
// close does not wait for an answer.
NotificationAnswer send_notification(const NotificationRequest& request, const std::function<bool()>& stop = nullptr,
                                     const NotificationPost& post = nullptr);

// `text` (an error's, curl's or Qt's) with `url`, a webhook's URL and so
// its key, replaced by `name`, and its path too, with or without its query:
// what an error shows of it when it shows the request (`POST
// /api/webhooks/<id>/<token>`) rather than the whole URL.
std::string without_secret_url(std::string text, const std::string& url, const std::string& name);

}  // namespace vml
