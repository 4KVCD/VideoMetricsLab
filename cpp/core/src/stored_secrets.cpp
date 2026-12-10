#include "vml/stored_secrets.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "vml/platform/secrets.h"

namespace vml {

namespace {

constexpr std::string_view encrypted_prefix = "dpapi:";

std::string base64(std::string_view bytes) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::size_t at = 0;
    for (; at + 2 < bytes.size(); at += 3) {
        const std::uint32_t n = (static_cast<unsigned char>(bytes[at]) << 16) |
                                (static_cast<unsigned char>(bytes[at + 1]) << 8) |
                                static_cast<unsigned char>(bytes[at + 2]);
        out += alphabet[n >> 18];
        out += alphabet[(n >> 12) & 63];
        out += alphabet[(n >> 6) & 63];
        out += alphabet[n & 63];
    }
    if (at < bytes.size()) {
        std::uint32_t n = static_cast<unsigned char>(bytes[at]) << 16;
        if (at + 1 < bytes.size()) {
            n |= static_cast<unsigned char>(bytes[at + 1]) << 8;
        }
        out += alphabet[n >> 18];
        out += alphabet[(n >> 12) & 63];
        out += at + 1 < bytes.size() ? alphabet[(n >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

std::optional<std::string> from_base64(std::string_view text) {
    std::string out;
    std::uint32_t bits = 0;
    int count = 0;
    for (const char c : text) {
        int value = -1;
        if (c >= 'A' && c <= 'Z') {
            value = c - 'A';
        } else if (c >= 'a' && c <= 'z') {
            value = c - 'a' + 26;
        } else if (c >= '0' && c <= '9') {
            value = c - '0' + 52;
        } else if (c == '+') {
            value = 62;
        } else if (c == '/') {
            value = 63;
        } else if (c == '=') {
            break;
        } else {
            return std::nullopt;
        }
        bits = (bits << 6) | static_cast<std::uint32_t>(value);
        count += 6;
        if (count >= 8) {
            count -= 8;
            out += static_cast<char>((bits >> count) & 0xFF);
        }
    }
    return out;
}

}  // namespace

std::string stored_secret(std::string_view secret, bool encrypted) {
    if (encrypted && !secret.empty()) {
        if (const std::optional<std::string> sealed = platform::protect_for_user(secret)) {
            return std::string(encrypted_prefix) + base64(*sealed);
        }
    }
    return std::string(secret);
}

std::optional<std::string> secret_of(std::string_view stored) {
    if (!secret_is_encrypted(stored)) {
        return std::string(stored);
    }
    const std::optional<std::string> sealed = from_base64(stored.substr(encrypted_prefix.size()));
    return sealed ? platform::reveal_for_user(*sealed) : std::nullopt;
}

bool secret_is_encrypted(std::string_view stored) {
    return stored.substr(0, encrypted_prefix.size()) == encrypted_prefix;
}

bool secrets_can_be_encrypted() { return platform::protect_for_user("check").has_value(); }

}  // namespace vml
