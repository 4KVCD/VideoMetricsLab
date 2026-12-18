// Per-user local secret encryption (Windows DPAPI).
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace vml::platform {

// Encrypts `secret` for the current Windows user on this machine via DPAPI so
// copied profiles or backups cannot expose credentials. Returns std::nullopt
// on macOS/Linux (not implemented) or on failure.
std::optional<std::string> protect_for_user(std::string_view secret);

// Decrypts bytes produced by protect_for_user(), returning std::nullopt if
// decryption fails (wrong user/machine, corrupted data, or unsupported OS).
std::optional<std::string> reveal_for_user(std::string_view protected_bytes);

}  // namespace vml::platform
