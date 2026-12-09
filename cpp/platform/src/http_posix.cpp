// http_post on Linux and macOS: the system's curl, its request (with the URL
// and the body, which can hold a key) read from a pipe it inherits, never
// from its command line, which any user of the system can see. On macOS
// through the proxy the system's settings give for the URL, as the window's
// Qt goes (curl reads only the environment's); on Linux as the environment
// says, as Qt does there.
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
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
// A Core Foundation object this code owns (a Copy or Create call's).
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

// One of the system's answers for a URL as curl takes it: none (direct), an
// HTTP or HTTPS proxy (curl's http://, which tunnels https through it) or a
// SOCKS one (socks5h://: the proxy finds the host); nothing for one curl
// cannot use (FTP's) or that names no host.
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

// What a proxy auto-configuration (PAC) script answers for `target`.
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

// The proxies `entry`'s PAC script (by its URL, or the script itself) gives
// for `target`. CFNetwork runs it on this thread's run loop: run here in a
// mode of its own, so nothing else of this thread's runs meanwhile, until
// it answers, `deadline` passes or `stop` says so.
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
    // Not run again: an answer after this (past the deadline) never comes.
    CFRunLoopRemoveSource(CFRunLoopGetCurrent(), loop_source, mode);
    CFRunLoopSourceInvalidate(loop_source);
    return std::move(answer.proxies);
}

// The proxy macOS's settings give for `url` (System Settings > Network >
// Proxies: none, a proxy, or a PAC script's answer), the first curl can use;
// nothing where they give none it can, and curl goes as its environment says.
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

HttpResponse http_post(const HttpRequest& request, std::chrono::seconds timeout, const std::function<bool()>& stop) {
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
    if (pipe(ends) != 0) {
        response.error = std::string("a pipe could not be made: ") + std::strerror(errno);
        return response;
    }
    // The request is written while curl reads it, from a thread: a webhook's
    // statistics of many videos, or a long {videos} message, fill a pipe
    // (16 to 64 KB) that nobody reads before curl starts, and a write
    // before then would wait for ever, past every timeout. The writing end
    // is this process's only (curl gets none of it: close on exec), so that
    // curl finds the request's end once it is closed; once curl has ended
    // (or never started), a write fails (EPIPE) rather than waiting, as this
    // process's copy of the reading end is closed once curl has started.
    fcntl(ends[1], F_SETFD, FD_CLOEXEC);
#ifdef F_SETNOSIGPIPE
    fcntl(ends[1], F_SETNOSIGPIPE, 1);
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif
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
    // Joined however curl's run ends: curl's end closed, it has written all
    // or found curl gone.
    const struct Joined {
        std::thread& thread;
        ~Joined() { thread.join(); }
    } joined{writer};
    ProcessOptions options;
    options.inherited_descriptors = {ends[0]};  // curl's now; closed here once it has started
    try {
        const ProcessOutput output =
            run_program(curl_command(ends[0]), timeout + std::chrono::seconds(5), options, stop);
        // The status is the output's last line (curl_config's write-out).
        // run_program ends every line it read with a newline, this one too:
        // found after it, the status would be empty.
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
        response.error = "curl was not found: it sends the notifications from the command line";
    } catch (const ProcessError& error) {
        response.error = error.what();
    }
    return response;
}

}  // namespace vml::platform
