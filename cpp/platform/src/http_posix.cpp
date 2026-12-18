// POSIX http_send() via system `curl`, passing the config (URL, headers, body)
// over an inherited pipe so secrets never appear in argv. Queries macOS system
// proxy settings via CFNetwork (curl only reads env vars); Linux uses env vars.
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>

#ifdef __APPLE__
#include <CFNetwork/CFNetwork.h>

#include <memory>
#endif

#include "vml/platform/blocking_calls.h"
#include "vml/platform/http.h"
#include "vml/platform/process.h"

#include "pipes_posix.h"

namespace vml::platform {

#ifdef __APPLE__
namespace {

struct CfRelease {
    void operator()(CFTypeRef ref) const {
        if (ref != nullptr) {
            CFRelease(ref);
        }
    }
};
// RAII wrapper for owned Core Foundation objects (from Copy/Create APIs).
using CfOwned = std::unique_ptr<const void, CfRelease>;

std::string cf_text(CFTypeRef value) {
    if (value == nullptr || CFGetTypeID(value) != CFStringGetTypeID()) {
        return {};
    }
    const auto text = static_cast<CFStringRef>(value);
    const CFIndex most = CFStringGetMaximumSizeForEncoding(CFStringGetLength(text), kCFStringEncodingUTF8) + 1;
    std::string bytes(static_cast<std::size_t>(most), '\0');
    if (!CFStringGetCString(text, bytes.data(), most, kCFStringEncodingUTF8)) {
        return {};
    }
    bytes.resize(std::strlen(bytes.c_str()));
    return bytes;
}

// Converts a macOS CFNetwork proxy dictionary to CurlProxy: direct (empty url),
// HTTP/HTTPS (http://, which curl tunnels HTTPS through), or SOCKS (socks5h://
// for remote DNS). Returns std::nullopt for unsupported types (e.g. FTP) or missing host/port.
std::optional<CurlProxy> curl_proxy(CFDictionaryRef proxy) {
    const CFTypeRef type = CFDictionaryGetValue(proxy, kCFProxyTypeKey);
    if (type == nullptr) {
        return std::nullopt;
    }
    if (CFEqual(type, kCFProxyTypeNone)) {
        return CurlProxy{};
    }
    const bool http = CFEqual(type, kCFProxyTypeHTTP) || CFEqual(type, kCFProxyTypeHTTPS);
    if (!http && !CFEqual(type, kCFProxyTypeSOCKS)) {
        return std::nullopt;
    }
    const std::string host = cf_text(CFDictionaryGetValue(proxy, kCFProxyHostNameKey));
    int port = 0;
    const CFTypeRef number = CFDictionaryGetValue(proxy, kCFProxyPortNumberKey);
    if (host.empty() || number == nullptr || CFGetTypeID(number) != CFNumberGetTypeID() ||
        !CFNumberGetValue(static_cast<CFNumberRef>(number), kCFNumberIntType, &port)) {
        return std::nullopt;
    }
    const std::string named = host.find(':') != std::string::npos ? "[" + host + "]" : host;  // IPv6
    return CurlProxy{(http ? "http://" : "socks5h://") + named + ":" + std::to_string(port),
                     cf_text(CFDictionaryGetValue(proxy, kCFProxyUsernameKey)),
                     cf_text(CFDictionaryGetValue(proxy, kCFProxyPasswordKey))};
}

// Result populated by the PAC evaluation callback.
struct PacAnswer {
    CfOwned proxies;
    bool done = false;
};

void pac_answered(void* client, CFArrayRef proxies, CFErrorRef error) {
    auto* answer = static_cast<PacAnswer*>(client);
    if (error == nullptr && proxies != nullptr) {
        answer->proxies.reset(CFRetain(proxies));
    }
    answer->done = true;
    CFRunLoopStop(CFRunLoopGetCurrent());
}

// Evaluates a PAC URL or inline JavaScript entry for `target` on a private
// CFRunLoop mode so unrelated run-loop sources on this thread do not fire.
// Stops when the script answers, `deadline` expires, or `stop` returns true.
CfOwned pac_proxies(CFDictionaryRef entry, CFURLRef target, std::chrono::steady_clock::time_point deadline,
                    const std::function<bool()>& stop) {
    PacAnswer answer;
    CFStreamClientContext context{0, &answer, nullptr, nullptr, nullptr};
    CfOwned source;
    if (const CFTypeRef script_url = CFDictionaryGetValue(entry, kCFProxyAutoConfigurationURLKey)) {
        source.reset(CFNetworkExecuteProxyAutoConfigurationURL(static_cast<CFURLRef>(script_url), target, pac_answered,
                                                               &context));
    } else if (const CFTypeRef script = CFDictionaryGetValue(entry, kCFProxyAutoConfigurationJavaScriptKey)) {
        source.reset(CFNetworkExecuteProxyAutoConfigurationScript(static_cast<CFStringRef>(script), target,
                                                                  pac_answered, &context));
    }
    if (source == nullptr) {
        return nullptr;
    }
    const auto loop_source = static_cast<CFRunLoopSourceRef>(const_cast<void*>(source.get()));
    const CFStringRef mode = CFSTR("com.videometricslab.pac");
    CFRunLoopAddSource(CFRunLoopGetCurrent(), loop_source, mode);
    while (!answer.done && std::chrono::steady_clock::now() < deadline && !(stop && stop())) {
        CFRunLoopRunInMode(mode, 0.1, true);
    }
    // Invalidate source so a late callback cannot fire after `answer` leaves scope.
    CFRunLoopRemoveSource(CFRunLoopGetCurrent(), loop_source, mode);
    CFRunLoopSourceInvalidate(loop_source);
    return std::move(answer.proxies);
}

// Queries macOS System Settings proxy configuration for `url` (direct, manual
// proxy, or PAC script) and returns the first entry curl can use, or
// std::nullopt to let curl fall back to environment variables.
std::optional<CurlProxy> system_proxy(const std::string& url, std::chrono::steady_clock::time_point deadline,
                                      const std::function<bool()>& stop) {
    const CfOwned settings(CFNetworkCopySystemProxySettings());
    const CfOwned text(CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(url.data()),
                                               static_cast<CFIndex>(url.size()), kCFStringEncodingUTF8, false));
    if (settings == nullptr || text == nullptr) {
        return std::nullopt;
    }
    const CfOwned target(CFURLCreateWithString(nullptr, static_cast<CFStringRef>(text.get()), nullptr));
    if (target == nullptr) {
        return std::nullopt;
    }
    const auto target_url = static_cast<CFURLRef>(target.get());
    const CfOwned proxies(CFNetworkCopyProxiesForURL(target_url, static_cast<CFDictionaryRef>(settings.get())));
    if (proxies == nullptr) {
        return std::nullopt;
    }
    const auto list = static_cast<CFArrayRef>(proxies.get());
    for (CFIndex at = 0; at < CFArrayGetCount(list); ++at) {
        const auto entry = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, at));
        const CFTypeRef type = CFDictionaryGetValue(entry, kCFProxyTypeKey);
        if (type != nullptr && (CFEqual(type, kCFProxyTypeAutoConfigurationURL) ||
                                CFEqual(type, kCFProxyTypeAutoConfigurationJavaScript))) {
            const CfOwned answered = pac_proxies(entry, target_url, deadline, stop);
            const auto from_script = static_cast<CFArrayRef>(answered.get());
            for (CFIndex one = 0; from_script != nullptr && one < CFArrayGetCount(from_script); ++one) {
                if (auto proxy = curl_proxy(static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(from_script, one)))) {
                    return proxy;
                }
            }
            continue;
        }
        if (auto proxy = curl_proxy(entry)) {
            return proxy;
        }
    }
    return std::nullopt;
}

}  // namespace
#endif

HttpResponse http_send(const HttpRequest& request, std::chrono::seconds timeout, const std::function<bool()>& stop) {
    blocking_call("HTTP request");
    HttpResponse response;
    const std::string_view url = request.url;
    if (url.substr(0, 8) != "https://" && !(request.plain_http && url.substr(0, 7) == "http://")) {
        response.error = request.plain_http ? "not an http or https URL" : "not an https URL";
        response.refused_url = true;
        return response;
    }
#ifdef __APPLE__
    const std::string config =
        curl_config(request, timeout, system_proxy(request.url, std::chrono::steady_clock::now() + timeout, stop));
#else
    const std::string config = curl_config(request, timeout);
#endif
    int ends[2];
    if (!make_private_pipe(ends)) {
        response.error = std::string("a pipe could not be made: ") + std::strerror(errno);
        return response;
    }
    // Stream the config on a background thread while curl reads it: large
    // webhook payloads can exceed the OS pipe buffer (16-64 KB) and would
    // deadlock if written before spawning curl. The write end is FD_CLOEXEC
    // so curl sees EOF when we close it, and fail_writes_without_reader() makes
    // writes return EPIPE if curl exits early or fails to start.
    fail_writes_without_reader(ends[1]);
    std::thread writer([&config, end = ends[1]] {
        std::size_t written = 0;
        while (written < config.size()) {
            const ssize_t now = write(end, config.data() + written, config.size() - written);
            if (now < 0 && errno == EINTR) {
                continue;
            }
            if (now <= 0) {
                break;
            }
            written += static_cast<std::size_t>(now);
        }
        close(end);
    });
    // Always join the writer thread regardless of how curl exits or throws.
    const struct Joined {
        std::thread& thread;
        ~Joined() { thread.join(); }
    } joined{writer};
    ProcessOptions options;
    options.inherited_descriptors = {ends[0]};  // Passed to curl; closed here after spawn.
    try {
        const ProcessOutput output =
            run_program(curl_command(ends[0]), timeout + std::chrono::seconds(5), options, stop);
        // Parse the HTTP status appended as the final line by curl's write-out.
        // Strip the trailing '\n' added by run_program()'s line reader first.
        std::string text = output.standard_output;
        if (!text.empty() && text.back() == '\n') {
            text.pop_back();
        }
        const std::size_t line = text.rfind('\n');
        const std::string code = line == std::string::npos ? text : text.substr(line + 1);
        response.status = code.empty() ? 0 : std::atoi(code.c_str());
        response.body = line == std::string::npos ? std::string() : text.substr(0, line);
        response.stopped = output.stopped;
        if (response.status == 0) {
            response.error = output.stopped     ? std::string("stopped")
                             : output.timed_out ? std::string("no answer in time")
                                                : universal_newlines(output.standard_error);
            while (!response.error.empty() && response.error.back() == '\n') {
                response.error.pop_back();
            }
            if (response.error.empty()) {
                response.error = "curl ended with " + exit_code_text(output.exit_code);
            }
        }
    } catch (const ProgramNotFound&) {
        response.error = "curl was not found: it sends the app's requests";
    } catch (const ProcessError& error) {
        response.error = error.what();
    }
    return response;
}

}  // namespace vml::platform
