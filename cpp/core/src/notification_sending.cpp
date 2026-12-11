#include "vml/notification_sending.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "vml/platform/http.h"

namespace vml {

namespace {

// `text` with each `secret` in it replaced by `name`.
std::string replaced(std::string text, const std::string& secret, const std::string& name) {
    if (secret.empty()) {
        return text;
    }
    for (std::size_t at = text.find(secret); at != std::string::npos; at = text.find(secret, at + name.size())) {
        text.replace(at, secret.size(), name);
    }
    return text;
}

}  // namespace

std::string without_secret_url(std::string text, const std::string& url, const std::string& name) {
    text = replaced(std::move(text), url, name);
    const std::size_t scheme = url.find("://");
    const std::size_t path = url.find('/', scheme == std::string::npos ? 0 : scheme + 3);
    if (path == std::string::npos || path + 1 >= url.size()) {
        return text;  // no path: nothing more to hide
    }
    text = replaced(std::move(text), url.substr(path), name);
    // The path without its query, where it is more than "/": every "/" in
    // an error ("Cannot POST /") would be the service's name.
    const std::string bare = url.substr(path, url.find('?', path) - path);
    return bare.size() > 1 ? replaced(std::move(text), bare, name) : text;
}

std::string without_secrets(std::string text, const NotificationRequest& request) {
    text = without_secret_url(std::move(text), request.url, request.service);
    for (const std::string& secret : request.secrets) {
        // A short one is left: as text it would be found in other words
        // ("401" holds a header value of "1"), and it is no key worth keeping.
        if (secret.size() >= 6) {
            text = replaced(std::move(text), secret, request.service);
        }
    }
    return text;
}

std::string service_answer(std::string_view body) {
    const nlohmann::json answer = nlohmann::json::parse(body, nullptr, false);
    if (answer.is_object()) {
        const auto text_at = [&answer](const char* key) -> std::string {
            const auto found = answer.find(key);
            return found != answer.end() && found->is_string() ? found->get<std::string>() : std::string();
        };
        if (const auto errors = answer.find("errors"); errors != answer.end() && errors->is_array()) {
            std::string joined;
            for (const nlohmann::json& error : *errors) {
                if (error.is_string()) {
                    joined += (joined.empty() ? "" : "; ") + error.get<std::string>();
                }
            }
            if (!joined.empty()) {
                return joined;  // Pushover
            }
        }
        if (const auto error = answer.find("error"); error != answer.end() && error->is_object()) {
            if (const auto message = error->find("message"); message != error->end() && message->is_string()) {
                return message->get<std::string>();  // Pushbullet
            }
        }
        for (const char* key : {"description", "errorDescription", "error", "message"}) {
            if (std::string text = text_at(key); !text.empty()) {
                return text;  // Telegram; Gotify; ntfy (and Gotify's short form); Discord
            }
        }
    }
    std::string start(body.substr(0, 200));  // Slack's "invalid_payload", a proxy's page
    std::replace(start.begin(), start.end(), '\n', ' ');
    std::replace(start.begin(), start.end(), '\r', ' ');
    return start;
}

std::optional<double> retry_after(int status, std::string_view body) {
    if (status != 429) {
        return std::nullopt;
    }
    const nlohmann::json answer = nlohmann::json::parse(body, nullptr, false);
    if (!answer.is_object() || !answer.contains("retry_after") || !answer["retry_after"].is_number()) {
        return std::nullopt;
    }
    const double seconds = answer["retry_after"].get<double>();
    return std::isfinite(seconds) && seconds >= 0 ? std::optional(seconds) : std::nullopt;
}

namespace {

// Waits `wait`, or less where `stop` says so first (asked every 100 ms):
// whether it waited it all.
bool waited_for(std::chrono::milliseconds wait, const std::function<bool()>& stop) {
    const auto end = std::chrono::steady_clock::now() + wait;
    for (;;) {
        if (stop && stop()) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= end) {
            return true;
        }
        std::this_thread::sleep_for(
            std::min<std::chrono::steady_clock::duration>(end - now, std::chrono::milliseconds(100)));
    }
}

}  // namespace

NotificationAnswer send_notification(const NotificationRequest& request, const std::function<bool()>& stop,
                                     const NotificationPost& post) {
    const platform::HttpRequest asked{request.url,     request.content_type, request.body,
                                      request.headers, request.plain_http,   "VideoMetricsLab/" VML_VERSION};
    const auto send = [&] {
        return post ? post(asked, stop) : platform::http_send(asked, std::chrono::seconds(20), stop);
    };
    platform::HttpResponse answer = send();
    // Discord asks to wait a moment when sent to too often: once, a short wait.
    if (const std::optional<double> wait = retry_after(answer.status, answer.body); wait && *wait <= 5.0) {
        if (waited_for(std::chrono::milliseconds(std::llround(*wait * 1000)), stop)) {
            answer = send();
        } else {
            answer = platform::HttpResponse{0, "", "stopped", false, true};
        }
    }
    NotificationAnswer result;
    result.sent = answer.status >= 200 && answer.status < 300;
    result.refused_url = answer.refused_url;
    result.stopped = answer.stopped;
    if (!result.sent) {
        const std::string why = answer.status == 0
                                    ? answer.error
                                    : "HTTP " + std::to_string(answer.status) +
                                          (answer.body.empty() ? std::string() : ": " + service_answer(answer.body));
        // An error can hold the URL, which for a webhook is its key, or its
        // path alone (the token in it); an answer could repeat a key.
        result.error = without_secrets(why, request);
    }
    return result;
}

}  // namespace vml
