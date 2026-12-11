// An HTTP request without a GUI toolkit: the notifications of both programs
// (notification_sending.h's send_notification), and the update check's
// (update_check.h), which must hold up neither the window's thread nor the
// program's end, as Qt's network does. WinHTTP on Windows, through the
// system's proxy settings; elsewhere the system's curl, given its request on
// a descriptor of its own, so that a URL, a header or a body holding a key is
// never on a command line, through macOS's proxy settings there (curl reads
// only the environment's).
#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vml::platform {

// A POST: where, its body and its headers; or a GET (`get`).
struct HttpRequest {
    std::string url;
    std::string content_type;
    std::string body;
    // Headers besides Content-Type ("Access-Token", ...), by name and value.
    std::vector<std::pair<std::string, std::string>> headers;
    // Whether an http:// URL is sent too (a server on the user's own
    // network); otherwise only https.
    bool plain_http = false;
    // Sent as the User-Agent ("VideoMetricsLab/2.7"); empty: the bare name
    // on Windows, curl's own elsewhere.
    std::string user_agent{};
    // A GET: no body or content type, redirects followed (from https only to
    // https), the answer packed on its way (gzip). On Windows up to 8 MB of
    // it is read; curl's is limited by the time alone.
    bool get = false;
};

// What the server answered: its HTTP status (0 when none came) and body, or
// why there was no answer.
struct HttpResponse {
    int status = 0;
    std::string body;
    std::string error;
    bool refused_url = false;  // not an https URL (nor http, where it may be): nothing was sent
    bool stopped = false;      // ended because the caller's `stop` said so
};

// Sends `request` (a POST follows no redirect), giving up after `timeout`, or
// once `stop` returns true (asked every 100 ms).
HttpResponse http_send(const HttpRequest& request, std::chrono::seconds timeout = std::chrono::seconds(20),
                       const std::function<bool()>& stop = nullptr);

// A proxy curl is told to use: its URL ("http://host:port",
// "socks5h://host:port"), with the user and password the settings give it;
// an empty URL is a direct connection.
struct CurlProxy {
    std::string url;
    std::string user;
    std::string password;
};

// curl's configuration for http_send's request (curl -K), each value quoted
// as curl reads a quoted value: backslashes, quotes and line breaks escaped.
// It asks for the status on the last line of the output. With `proxy`,
// through it (or directly); without, as curl's environment says.
std::string curl_config(const HttpRequest& request, std::chrono::seconds timeout,
                        const std::optional<CurlProxy>& proxy = std::nullopt);

// The command that runs curl with that configuration, read from the
// descriptor `config` (curl -K /dev/fd/N). -q, first (curl reads it only
// there), keeps the user's ~/.curlrc out: a line there such as `insecure`
// (no TLS checks for the keys), `location` (the POST followed elsewhere) or
// `verbose` (the webhook's token on standard error) would apply to this
// request too.
std::vector<std::string> curl_command(int config);

}  // namespace vml::platform
