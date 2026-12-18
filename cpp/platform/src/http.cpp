#include "vml/platform/http.h"

namespace vml::platform {

namespace {

// Formats `text` as a double-quoted value for a curl `-K` config file.
std::string curl_quoted(std::string_view text) {
    std::string quoted = "\"";
    for (const char c : text) {
        switch (c) {
        case '\\':
            quoted += "\\\\";
            break;
        case '"':
            quoted += "\\\"";
            break;
        case '\n':
            quoted += "\\n";
            break;
        case '\r':
            quoted += "\\r";
            break;
        case '\t':
            quoted += "\\t";
            break;
        default:
            quoted += c;
        }
    }
    return quoted + "\"";
}

}  // namespace

std::string curl_config(const HttpRequest& request, std::chrono::seconds timeout,
                        const std::optional<CurlProxy>& proxy) {
    std::string config;
    config += "url = " + curl_quoted(request.url) + "\n";
    config += request.plain_http ? "proto = \"=https,http\"\n" : "proto = \"=https\"\n";
    if (!request.user_agent.empty()) {
        config += "user-agent = " + curl_quoted(request.user_agent) + "\n";
    }
    if (proxy && proxy->url.empty()) {
        config += "noproxy = \"*\"\n";
    } else if (proxy) {
        config += "proxy = " + curl_quoted(proxy->url) + "\n";
        if (!proxy->user.empty()) {
            config += "proxy-user = " + curl_quoted(proxy->user + ":" + proxy->password) + "\n";
        }
    }
    if (request.get) {
        config += "compressed\nlocation\nproto-redir = \"=https\"\n";
    } else {
        config += "header = " + curl_quoted("Content-Type: " + request.content_type) + "\n";
        config += "data-binary = " + curl_quoted(request.body) + "\n";
    }
    for (const auto& [name, value] : request.headers) {
        config += "header = " + curl_quoted(name + ": " + value) + "\n";
    }
    config += "max-time = " + std::to_string(timeout.count()) + "\n";
    config += "silent\n";
    config += "show-error\n";
    config += "write-out = \"\\n%{http_code}\"\n";
    return config;
}

std::vector<std::string> curl_command(int config) { return {"curl", "-q", "-K", "/dev/fd/" + std::to_string(config)}; }

}  // namespace vml::platform
