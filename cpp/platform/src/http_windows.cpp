// Windows http_send() implementation using WinHTTP.
#include "text_windows.h"  // Must precede <winhttp.h>.

#include <winhttp.h>

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "vml/platform/blocking_calls.h"
#include "vml/platform/http.h"

namespace vml::platform {

namespace {

struct InternetHandle {
    HINTERNET handle = nullptr;
    explicit InternetHandle(HINTERNET opened) : handle(opened) {}
    InternetHandle(const InternetHandle&) = delete;
    InternetHandle& operator=(const InternetHandle&) = delete;
    ~InternetHandle() {
        if (handle != nullptr) {
            WinHttpCloseHandle(handle);
        }
    }
};

// Formats GetLastError() using system and winhttp.dll message tables.
std::string last_error(const char* what) {
    const DWORD code = GetLastError();
    wchar_t* text = nullptr;
    const HMODULE module = GetModuleHandleW(L"winhttp.dll");
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_FROM_HMODULE |
                       FORMAT_MESSAGE_IGNORE_INSERTS,
                   module, code, 0, reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::string message = std::string(what) + " failed (" + std::to_string(code) + ")";
    if (text != nullptr) {
        std::string said = narrow(text);
        while (!said.empty() && (said.back() == '\n' || said.back() == '\r' || said.back() == ' ')) {
            said.pop_back();
        }
        message += ": " + said;
        LocalFree(text);
    }
    return message;
}

// Enforces a single total deadline and `stop` cancellation across the entire
// request. WinHttpSetTimeouts applies per phase (DNS, connect, send, receive),
// which could otherwise allow 4x the requested timeout. Closes the request
// handle on expiration or cancellation to abort any blocked WinHTTP call.
class Deadline {
public:
    Deadline(HINTERNET request, std::chrono::milliseconds timeout, const std::function<bool()>& stop)
        : request_(request), watch_([this, timeout, &stop] {
              const auto deadline = std::chrono::steady_clock::now() + timeout;
              std::unique_lock lock(mutex_);
              while (!stopped_) {
                  if (stop && stop()) {
                      cancelled_ = true;
                  }
                  if (cancelled_ || std::chrono::steady_clock::now() >= deadline) {
                      WinHttpCloseHandle(request_);
                      closed_ = true;
                      return;
                  }
                  woken_.wait_until(lock, std::min(deadline, std::chrono::steady_clock::now() + poll));
              }
          }) {}
    Deadline(const Deadline&) = delete;
    Deadline& operator=(const Deadline&) = delete;
    ~Deadline() { stop(); }

    // Returns true if `stop` triggered cancellation (call after stop()).
    bool cancelled() const { return cancelled_; }

    // Stops the watchdog thread; returns true if the watchdog closed the handle.
    bool stop() {
        {
            const std::lock_guard lock(mutex_);
            stopped_ = true;
        }
        woken_.notify_all();
        if (watch_.joinable()) {
            watch_.join();
        }
        return closed_;
    }

private:
    static constexpr std::chrono::milliseconds poll{100};
    HINTERNET request_;
    std::mutex mutex_;
    std::condition_variable woken_;
    bool stopped_ = false;
    bool closed_ = false;
    bool cancelled_ = false;
    std::thread watch_;  // Declared last so it starts after all other members are initialized.
};

// Sends headers/body on `request` and reads the HTTP status and response body.
void exchange(HINTERNET request, const HttpRequest& asked, HttpResponse& response) {
    std::wstring headers;
    const auto add_header = [&headers](const std::string& name, const std::string& value) {
        headers += (headers.empty() ? L"" : L"\r\n") + widen(name) + L": " + widen(value);
    };
    if (!asked.get) {
        add_header("Content-Type", asked.content_type);
    }
    for (const auto& [name, value] : asked.headers) {
        add_header(name, value);
    }
    // Cap POST response body at 64 KB (enough for error diagnostics) and GET at 8 MB.
    const std::size_t most = asked.get ? 8 * 1024 * 1024 : 64 * 1024;
    const std::string_view body = asked.body;
    if (!WinHttpSendRequest(request, headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
                            static_cast<DWORD>(headers.size()),
                            const_cast<char*>(body.data()), static_cast<DWORD>(body.size()),
                            static_cast<DWORD>(body.size()), 0) ||
        !WinHttpReceiveResponse(request, nullptr)) {
        response.error = last_error("The request");
        return;
    }
    DWORD status = 0;
    DWORD size = sizeof status;
    WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                        &status, &size, WINHTTP_NO_HEADER_INDEX);
    response.status = static_cast<int>(status);
    for (;;) {
        DWORD available = 0;
        if (!WinHttpQueryDataAvailable(request, &available) || available == 0) {
            break;
        }
        std::string chunk(available, '\0');
        DWORD read = 0;
        if (!WinHttpReadData(request, chunk.data(), available, &read) || read == 0) {
            break;
        }
        response.body.append(chunk.data(), read);
        if (response.body.size() > most) {
            break;
        }
    }
}

}  // namespace

HttpResponse http_send(const HttpRequest& asked, std::chrono::seconds timeout, const std::function<bool()>& stop) {
    blocking_call("HTTP request");
    HttpResponse response;
    const std::wstring wide_url = widen(asked.url);
    URL_COMPONENTS parts{};
    parts.dwStructSize = sizeof parts;
    parts.dwHostNameLength = static_cast<DWORD>(-1);
    parts.dwUrlPathLength = static_cast<DWORD>(-1);
    parts.dwExtraInfoLength = static_cast<DWORD>(-1);
    const bool cracked = WinHttpCrackUrl(wide_url.c_str(), 0, 0, &parts);
    const bool secure = cracked && parts.nScheme == INTERNET_SCHEME_HTTPS;
    if (!secure && !(cracked && asked.plain_http && parts.nScheme == INTERNET_SCHEME_HTTP)) {
        response.error = asked.plain_http ? "not an http or https URL" : "not an https URL";
        response.refused_url = true;
        return response;
    }
    const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
    const std::wstring path = std::wstring(parts.lpszUrlPath, parts.dwUrlPathLength) +
                              std::wstring(parts.lpszExtraInfo, parts.dwExtraInfoLength);
    const std::wstring agent = widen(asked.user_agent);
    const InternetHandle session(WinHttpOpen(agent.empty() ? L"VideoMetricsLab" : agent.c_str(),
                                             WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                             WINHTTP_NO_PROXY_BYPASS, 0));
    if (session.handle == nullptr) {
        response.error = last_error("WinHttpOpen");
        return response;
    }
    const int milliseconds = static_cast<int>(std::chrono::milliseconds(timeout).count());
    WinHttpSetTimeouts(session.handle, milliseconds, milliseconds, milliseconds, milliseconds);
    const InternetHandle connection(WinHttpConnect(session.handle, host.c_str(), parts.nPort, 0));
    if (connection.handle == nullptr) {
        response.error = last_error("WinHttpConnect");
        return response;
    }
    InternetHandle request(WinHttpOpenRequest(connection.handle, asked.get ? L"GET" : L"POST", path.c_str(), nullptr,
                                              WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                              secure ? WINHTTP_FLAG_SECURE : 0));
    if (request.handle == nullptr) {
        response.error = last_error("WinHttpOpenRequest");
        return response;
    }
    if (asked.get) {
        DWORD packed = WINHTTP_DECOMPRESSION_FLAG_ALL;
        WinHttpSetOption(request.handle, WINHTTP_OPTION_DECOMPRESSION, &packed, sizeof packed);
    } else {
        // Never follow redirects on POST so webhook URLs/tokens cannot leak to another host.
        DWORD no_redirects = WINHTTP_DISABLE_REDIRECTS;
        WinHttpSetOption(request.handle, WINHTTP_OPTION_DISABLE_FEATURE, &no_redirects, sizeof no_redirects);
    }
    Deadline deadline(request.handle, timeout, stop);
    exchange(request.handle, asked, response);
    if (deadline.stop()) {
        request.handle = nullptr;  // Already closed by Deadline watchdog.
        response = HttpResponse();
        response.stopped = deadline.cancelled();
        response.error = response.stopped ? "stopped" : "no answer in time";
    }
    return response;
}

}  // namespace vml::platform
